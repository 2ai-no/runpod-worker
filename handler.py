"""One bounded RunPod job per image; durable callback and polling fallback."""
from __future__ import annotations

import http.client
import json
import multiprocessing
import os
import sys
import threading
import time
from typing import Any
from urllib.parse import urlsplit

from contract import Callback, ContractError, DEFAULT_ORIGIN, validate_callback, validate_origin, validate_request, valid_runtime_site_token

ERROR_MESSAGES = {
    "model_startup_failed": "Modellene kunne ikke lastes. Kontroller GPU, modellcache og worker-oppsett.",
    "model_inference_failed": "Bildeanalysen feilet. Kontroller GPU-minne og worker-oppsett før et eventuelt nytt forsøk.",
    "invalid_model_output": "Modellen ga ikke gyldige strukturerte data. Ingen gjenstander er opprettet.",
    "model_output_time_limit": "Modellen nådde tidsgrensen før et gyldig forslag var ferdig. Ingen ny analyse er startet automatisk.",
    "model_output_token_limit": "Modellen nådde svarlengdegrensen før et gyldig forslag var ferdig. Ingen ny analyse er startet automatisk.",
    "analysis_timeout": "Tidsgrensen for analysen ble nådd. GPU-prosessen er stoppet; ingen ny analyse er startet automatisk.",
    "worker_unavailable": "GPU-prosessen er utilgjengelig. Start workeren på nytt før et eventuelt nytt forsøk.",
    "worker_busy": "Workeren behandler allerede ett bilde. Sett samtidige jobber til 1.",
    "invalid_request": "Forespørselen oppfyller ikke Sakora-kontrakten. Kontroller bilde, ID, modell og callback-oppsett.",
}
MAX_CALLBACK_BYTES = 256 * 1024
FATAL_ERRORS = {"analysis_timeout", "worker_unavailable", "model_inference_failed", "model_startup_failed"}


def env_int(name: str, default: int, lower: int, upper: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        raise RuntimeError("invalid_worker_configuration") from None
    if not lower <= value <= upper:
        raise RuntimeError("invalid_worker_configuration")
    return value


def settings_from_env() -> dict[str, Any]:
    mode = os.getenv("SAKORA_CALLBACK_MODE", "sites")
    if mode not in ("sites", "cloudflare") or (mode == "cloudflare" and not os.getenv("SAKORA_ORIGIN")):
        raise RuntimeError("invalid_worker_configuration")
    return {
        "origin": validate_origin(os.getenv("SAKORA_ORIGIN", DEFAULT_ORIGIN)),
        "grounding": os.getenv("ENABLE_GROUNDING", "1") == "1",
        "tiles": os.getenv("ENABLE_TILES", "0") == "1",
        "verify_crops": env_int("VERIFY_CROPS_MAX", 2, 0, 8),
        "max_new_tokens": env_int("MAX_NEW_TOKENS", 3072, 512, 4096),
        "run_seconds": env_int("WORKER_TIMEOUT_SECONDS", 145, 40, 155),
        "startup_seconds": env_int("MODEL_STARTUP_TIMEOUT_SECONDS", 300, 60, 1800),
        "box_threshold": env_int("BOX_THRESHOLD_PERCENT", 35, 10, 90) / 100,
    }


class CallbackSender:
    def __init__(self, callback: Callback | None, job_id: str, origin: str):
        # Validate again at the boundary that can actually transmit credentials.
        self.callback = validate_callback(
            {"url": callback.url, "token": callback.token}
            if callback else None, job_id, origin,
        )
        # Optional operator-owned runtime secret. It is NEVER accepted in job
        # input, copied into GPU-process settings or fetched by this package.
        self.mode = os.getenv("SAKORA_CALLBACK_MODE", "sites")
        if self.mode not in ("sites", "cloudflare"):
            raise RuntimeError("invalid_worker_configuration")
        candidate = os.getenv("SAKORA_SITE_ACCESS_TOKEN", "")
        self.site_access_token = candidate if valid_runtime_site_token(candidate) else ""

    @property
    def configured(self) -> bool:
        return self.callback is not None and (self.mode == "cloudflare" or bool(self.site_access_token))

    def send(self, payload: dict[str, Any], *, attempts: int = 1) -> bool:
        if not self.configured:
            return False
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(body) > MAX_CALLBACK_BYTES:
            return False
        url = urlsplit(self.callback.url)
        for attempt in range(min(3, max(1, attempts))):
            connection = None
            try:
                # A direct HTTPS connection does not inherit proxy credentials
                # or follow redirects. Tokens can only go to the exact origin
                # and callback path validated above. No response body is read.
                connection = http.client.HTTPSConnection(url.hostname, 443, timeout=2.0)
                headers = {
                    "Content-Type": "application/json",
                    "Content-Length": str(len(body)),
                    "X-Sakora-Job-Token": self.callback.token,
                }
                if self.mode == "sites":
                    headers["OAI-Sites-Authorization"] = "Bearer " + self.site_access_token
                connection.request("POST", url.path, body=body, headers=headers)
                status = connection.getresponse().status
                if 200 <= status < 300:
                    return True
                if status not in (408, 429) and status < 500:
                    return False  # 3xx/401/403 are never followed or re-targeted.
            except (OSError, http.client.HTTPException):
                pass  # Do not log exception strings or headers.
            finally:
                if connection is not None:
                    connection.close()
            if attempt + 1 < min(3, max(1, attempts)):
                time.sleep(0.25 * (attempt + 1))
        return False


class GpuService:
    """Keep weights warm, but kill the GPU subprocess on a job deadline."""
    def __init__(self, settings: dict[str, Any]):
        self.settings = settings
        self.process = None
        self.connection = None
        self.lock = threading.Lock()

    def start(self) -> None:
        from engine import child_main
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe(duplex=True)
        process = context.Process(target=child_main, args=(child, self.settings), daemon=True)
        # start() runs once, before the SDK accepts jobs. The GPU child must not
        # inherit the optional Site service secret through its environment.
        site_secret = os.environ.pop("SAKORA_SITE_ACCESS_TOKEN", None)
        try:
            process.start()
        finally:
            if site_secret is not None:
                os.environ["SAKORA_SITE_ACCESS_TOKEN"] = site_secret
        child.close()
        self.connection, self.process = parent, process
        end = time.monotonic() + self.settings["startup_seconds"]
        while time.monotonic() < end and process.is_alive():
            if parent.poll(min(1.0, max(0.01, end - time.monotonic()))):
                try:
                    message = parent.recv()
                except EOFError:
                    break
                if message.get("kind") == "ready":
                    return
                break
        self.stop()
        raise RuntimeError("model_startup_failed")

    def stop(self) -> None:
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=2)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=1)
        if self.connection is not None:
            self.connection.close()
        self.process, self.connection = None, None

    def run(self, request: Any, callback: CallbackSender) -> dict[str, Any]:
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("worker_busy")
        try:
            if self.process is None or not self.process.is_alive():
                raise RuntimeError("worker_unavailable")
            deadline = time.monotonic() + self.settings["run_seconds"]
            # The child receives no job token, Site token, callback URL, API key,
            # original archive bytes or arbitrary caller-provided prompt.
            self.connection.send({"image": request.image, "image_id": request.image_id,
                                  "seconds": self.settings["run_seconds"] - 8})
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.stop()
                    raise RuntimeError("analysis_timeout")
                if not self.connection.poll(min(0.5, remaining)):
                    if not self.process.is_alive():
                        self.stop()
                        raise RuntimeError("worker_unavailable")
                    continue
                try:
                    message = self.connection.recv()
                except EOFError:
                    self.stop()
                    raise RuntimeError("worker_unavailable") from None
                if message["kind"] == "progress":
                    callback.send({"kind": "progress", "stage": message["stage"]})
                elif message["kind"] == "result":
                    return message["output"]
                elif message["kind"] == "error":
                    raise RuntimeError(message["code"])
        finally:
            self.lock.release()


SETTINGS: dict[str, Any] | None = None
SERVICE: GpuService | None = None


def handler(job: dict[str, Any]) -> dict[str, Any]:
    """Return VisionOutput directly, so RunPod /status is a real fallback."""
    started = time.monotonic()
    request, callback = None, None
    try:
        settings = SETTINGS or settings_from_env()
        request = validate_request(job.get("input") if isinstance(job, dict) else None, settings["origin"])
        callback = CallbackSender(request.callback, request.job_id, settings["origin"])
        if SERVICE is None:
            raise RuntimeError("worker_unavailable")
        output = SERVICE.run(request, callback)
        execution_ms = round((time.monotonic() - started) * 1000)
        payload: dict[str, Any] = {"kind": "result", "output": output, "executionMs": execution_ms}
        provider_id = job.get("id")
        if isinstance(provider_id, str) and len(provider_id) <= 200 and provider_id.isascii():
            payload["providerJobId"] = provider_id
        delivered = callback.send(payload, attempts=3)
        if not delivered:
            output["warnings"].append(
                "Callback er ikke konfigurert. Hold Bildeanalyse åpen til appen har hentet og lagret resultatet fra RunPod."
                if not callback.configured else
                "Resultatet ble ikke bekreftet lagret via callback. Hold Bildeanalyse åpen og hent jobbstatus innen RunPods lagringstid."
            )
        return output
    except Exception as exc:
        code = "invalid_request" if isinstance(exc, ContractError) else str(exc)
        message = ERROR_MESSAGES.get(code, ERROR_MESSAGES["model_inference_failed"])
        if callback is not None:
            callback.send({"kind": "error", "error": message}, attempts=2)
        if code in FATAL_ERRORS:
            if SERVICE is not None:
                SERVICE.stop()
            # Verified against runpod==1.8.1 rp_job.run_job: these top-level
            # fields become error + stopPod. The dead GPU service is retired;
            # it cannot remain a warm worker failing all subsequent images.
            return {"error": message, "refresh_worker": True}
        # SDK sees only a fixed safe message. Never return request/exception
        # representations, callback secrets or raw generated model responses.
        raise RuntimeError(message) from None
    finally:
        if request is not None:
            request.image.close()


def main() -> None:
    global SETTINGS, SERVICE
    import runpod
    from deployment import configure_model_cache
    configure_model_cache()
    SETTINGS = settings_from_env()
    SERVICE = GpuService(SETTINGS)
    # Load before accepting jobs. Qwen must be in Runpod's host cache; only the
    # smaller pinned detector can download into writable local storage.
    SERVICE.start()
    try:
        runpod.serverless.start({"handler": handler})
    finally:
        SERVICE.stop()


if __name__ == "__main__":
    if sys.argv[1:] == ["--describe"]:
        from deployment import describe
        print(json.dumps(describe(), ensure_ascii=False, sort_keys=True))
    else:
        main()
