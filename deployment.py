"""Public worker description, GPU checks and pinned model delivery."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def descriptor() -> dict:
    # This describes capabilities, not health or successful GPU verification.
    return json.loads((ROOT / "deployment" / "worker.json").read_text(encoding="utf-8"))


def build_info() -> dict:
    path = ROOT / "build-info.json"
    if not path.exists():
        return {"sourceCommit": None, "modelsBaked": False}
    info = json.loads(path.read_text(encoding="utf-8"))
    return {"sourceCommit": info["sourceCommit"], "modelsBaked": info["modelsBaked"]}


def describe() -> dict:
    return {**descriptor(), "build": build_info()}


def configure_model_cache() -> None:
    if build_info()["modelsBaked"]:
        # A baked release must use its pinned local files, never fall back to a
        # model download on a paid worker when the cache is missing/overmounted.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


def complete_snapshot(cache: Path, repository: str, revision: str) -> Path | None:
    """Select the exact pinned revision, never refs/main or another snapshot.

    HF snapshots may use symlinks into blobs. is_file() follows them and rejects
    interrupted downloads with dangling links. The real loaders validate content.
    """
    path = cache / ("models--" + repository.replace("/", "--")) / "snapshots" / revision
    if not (path / "config.json").is_file():
        return None
    index = path / "model.safetensors.index.json"
    try:
        weights = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
        if not weights or any(not isinstance(name, str) or Path(name).name != name
                              or "/" in name or "\\" in name
                              or not (path / name).is_file() or (path / name).stat().st_size == 0
                              for name in weights):
            return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return path


def model_source(repository: str, revision: str) -> str:
    """Use provider cache read-only; only DINO may download in managed mode."""
    from contract import QWEN_MODEL, QWEN_REVISION, DINO_MODEL, DINO_REVISION
    if (repository, revision) not in ((QWEN_MODEL, QWEN_REVISION), (DINO_MODEL, DINO_REVISION)):
        raise RuntimeError("unsupported_model_revision")
    mode = os.environ.get("SAKORA_MODEL_DELIVERY", "runpod")
    if mode not in ("runpod", "download"):
        raise RuntimeError("invalid_model_delivery")
    provider_cache = Path(os.environ.get("RUNPOD_MODEL_CACHE", "/runpod-volume/huggingface-cache/hub"))
    snapshot = complete_snapshot(provider_cache, repository, revision)
    if snapshot is not None:
        print(f"model_cache_hit repository={repository} revision={revision}", flush=True)
        return str(snapshot)
    if mode == "runpod" and repository == QWEN_MODEL:
        # No silent 18-GB download on a paid GPU if Model was not configured.
        raise RuntimeError("required_runpod_model_cache_missing")
    local_cache = Path(os.environ.get("HF_HOME", "/opt/models")) / "hub"
    if local_cache.resolve() == provider_cache.resolve() or provider_cache.resolve() in local_cache.resolve().parents:
        raise RuntimeError("model_download_cache_must_be_writable_local_storage")
    snapshot = complete_snapshot(local_cache, repository, revision)
    if snapshot is not None:
        print(f"model_local_cache_hit repository={repository} revision={revision}", flush=True)
        return str(snapshot)
    # The HF downloader locks blobs and resumes partial files; do not mistake a
    # directory left by an interrupted download for a complete snapshot.
    from huggingface_hub import snapshot_download
    print(f"model_download_start repository={repository} revision={revision}", flush=True)
    try:
        snapshot_download(repo_id=repository, revision=revision, cache_dir=str(local_cache),
                          allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt", "*.model"],
                          max_workers=4)
    except Exception:
        # Never surface an SDK exception containing a token, URL or headers.
        raise RuntimeError("model_download_failed") from None
    snapshot = complete_snapshot(local_cache, repository, revision)
    if snapshot is None:
        raise RuntimeError("model_download_incomplete")
    return str(snapshot)


def validate_gpu(torch) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("unsupported_gpu_configuration")
    capability = ".".join(map(str, torch.cuda.get_device_capability(0)))
    if capability not in descriptor()["supportedComputeCapabilities"]:
        # cu126 is not a Blackwell image. Fail before downloading/loading models.
        raise RuntimeError("unsupported_gpu_configuration")
