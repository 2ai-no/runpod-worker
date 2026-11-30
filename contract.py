"""CPU-only boundary for sakora-vision-v1; no model or network imports."""
from __future__ import annotations

import base64
import binascii
import io
import json
import math
import re
import warnings
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from PIL import Image, ImageOps, UnidentifiedImageError

SCHEMA_VERSION = "sakora-vision-v1"
DEFAULT_ORIGIN = "https://sakora.no"
QWEN_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
DINO_MODEL = "IDEA-Research/grounding-dino-base"
# Revisions observed on the official model repositories, 2026-11-27 (Europe/Oslo).
QWEN_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
DINO_REVISION = "12bdfa3120f3e7ec7b434d90674b3396eccf88eb"
MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_INPUT_PIXELS = 20_000_000
MAX_IMAGE_SIDE = 2560
MAX_OBJECTS = 80
MAX_OVERVIEW_OBJECTS = 40
MAX_JSON_BYTES = 96 * 1024
CATEGORIES = (
    "Møbler", "Elektronikk", "Klær og tekstiler", "Kjøkkenutstyr", "Verktøy",
    "Barn og leker", "Bøker og medier", "Kunst og samleobjekter", "Dokumenter",
    "Sports- og fritidsutstyr", "Annet",
)
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,159}\Z")
_SECRET = re.compile(r"[\x21-\x7e]{16,8192}\Z")
_MIME_FORMAT = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}


class ContractError(ValueError):
    """Messages are fixed codes; never echo request data or model output."""


@dataclass
class ProposalParseDiagnostics:
    """Counters only; no generated content or exceptions are retained.

    decoded_json_records counts JSON values decoded before validation, including
    the done marker and invalid shapes. validated_objects counts field-validated
    object records, including omitted_objects beyond the retained overview cap.
    These counters do not establish visual correctness. line_index is the last
    visited 1-based physical line (0 before iteration); line_count includes blank
    lines, as returned by str.splitlines.
    Counts describe progress up to the first failure, not the unparsed remainder.
    response_bytes saturates at MAX_JSON_BYTES + 1 to indicate an oversized reply;
    line counts are 0 when size validation stops parsing before line inspection.
    """
    response_bytes: int = 0
    line_count: int = 0
    line_index: int = 0
    decoded_json_records: int = 0
    validated_objects: int = 0
    omitted_objects: int = 0

    def reset(self) -> None:
        self.response_bytes = self.line_count = self.line_index = 0
        self.decoded_json_records = self.validated_objects = self.omitted_objects = 0

    def log_fields(self) -> dict[str, int]:
        def bounded(value: int, limit: int) -> int:
            return min(limit, max(0, value)) if type(value) is int else 0

        # Fixed keys and bounded exact ints even if an internal caller supplies
        # a malformed diagnostics object. Never serialize __dict__ or repr().
        return {
            "response_bytes": bounded(self.response_bytes, MAX_JSON_BYTES + 1),
            "line_count": bounded(self.line_count, MAX_JSON_BYTES + 1),
            "line_index": bounded(self.line_index, MAX_JSON_BYTES + 1),
            "decoded_json_records": bounded(self.decoded_json_records, MAX_JSON_BYTES + 1),
            "validated_objects": bounded(self.validated_objects, MAX_JSON_BYTES + 1),
            "omitted_objects": bounded(self.omitted_objects, MAX_JSON_BYTES + 1),
        }


@dataclass(frozen=True)
class Callback:
    url: str
    token: str = field(repr=False)


@dataclass(frozen=True)
class Request:
    job_id: str
    image_id: str
    image_sha256: str
    image: Image.Image = field(repr=False)
    model: str
    callback: Callback | None = field(repr=False)


def valid_id(value: Any) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ContractError("invalid_identifier")
    return value


def validate_origin(value: str) -> str:
    try:
        p = urlsplit(value)
        if (
            p.scheme != "https" or not p.hostname or p.username or p.password
            or p.port is not None or p.path or p.query or p.fragment
            or value != f"https://{p.hostname}" or "." not in p.hostname
            or not re.fullmatch(r"[a-z0-9.-]+", p.hostname)
        ):
            raise ContractError("invalid_site_origin")
    except ValueError:
        raise ContractError("invalid_site_origin") from None
    return value


def validate_callback(raw: Any, job_id: str, origin: str) -> Callback | None:
    origin = validate_origin(origin)
    valid_id(job_id)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ContractError("invalid_callback")
    if "site_access_token" in raw:
        raise ContractError("site_access_token_must_not_be_in_job")
    expected = origin + "/api/vision/callback/" + job_id
    # Exact string comparison forbids alternate hosts, ports, paths, queries,
    # encoded traversal, credentials, fragments and redirect destinations.
    if raw.get("url") != expected:
        raise ContractError("callback_origin_or_path_mismatch")
    if not isinstance(raw.get("token"), str) or not _SECRET.fullmatch(raw["token"]):
        raise ContractError("invalid_callback_token")
    return Callback(expected, raw["token"])


def valid_runtime_site_token(value: Any) -> bool:
    return isinstance(value, str) and bool(_SECRET.fullmatch(value))


def decode_image(encoded: Any, mime: Any) -> Image.Image:
    if not isinstance(mime, str) or mime not in _MIME_FORMAT or not isinstance(encoded, str):
        raise ContractError("invalid_image_format")
    if not encoded or len(encoded) > ((MAX_IMAGE_BYTES + 2) // 3) * 4:
        raise ContractError("image_too_large_or_empty")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise ContractError("invalid_image_base64") from None
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ContractError("image_too_large_or_empty")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as source:
                if source.format != _MIME_FORMAT[mime] or getattr(source, "n_frames", 1) != 1:
                    raise ContractError("image_mime_mismatch_or_animated")
                width, height = source.size
                if min(width, height) < 16 or width * height > MAX_INPUT_PIXELS:
                    raise ContractError("invalid_image_dimensions")
                source.load()
                # Only a received analysis copy is handled here. No archive
                # write, source-path access, URL fetch or original replacement.
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
                image.info.clear()
                return image
    except ContractError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError,
            Image.DecompressionBombWarning):
        raise ContractError("invalid_image_data") from None


def validate_request(raw: Any, origin: str = DEFAULT_ORIGIN) -> Request:
    if not isinstance(raw, dict) or raw.get("pipeline_version") != SCHEMA_VERSION:
        raise ContractError("invalid_pipeline_version")
    job_id, image_id = valid_id(raw.get("job_id")), valid_id(raw.get("image_id"))
    sha = raw.get("image_sha256")
    if not isinstance(sha, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", sha):
        raise ContractError("invalid_original_sha256")
    # The hash identifies the archive original. It must NOT be compared to the
    # derivative bytes, which deliberately have a different digest.
    if raw.get("model") != QWEN_MODEL:
        raise ContractError("unsupported_model")
    callback = validate_callback(raw.get("callback"), job_id, origin)
    return Request(job_id, image_id, sha.lower(),
                   decode_image(raw.get("image_base64"), raw.get("image_mime")),
                   QWEN_MODEL, callback)


def _reject_constant(_: str) -> None:
    raise ContractError("invalid_model_json_number")


def parse_model_json(text: Any) -> dict[str, Any]:
    if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_JSON_BYTES:
        raise ContractError("invalid_model_json_size")
    text = text.strip()
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL | re.IGNORECASE)
        if not match:
            raise ContractError("invalid_model_json_fence")
        text = match.group(1).strip()
    try:
        value = json.loads(text, parse_constant=_reject_constant)
    except (json.JSONDecodeError, RecursionError, ValueError):
        raise ContractError("invalid_model_json") from None
    if not isinstance(value, dict):
        raise ContractError("invalid_model_json_object")
    return value


def clean_text(value: Any, limit: int = 600) -> str:
    if not isinstance(value, str):
        return ""
    # Retained strings are data. They are never interpreted as commands,
    # templates, URLs, Python or a second system prompt.
    value = "".join(c for c in value if c >= " " or c in "\n\t")
    return value.strip()[:limit]


def normalized_bbox(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    if any(isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) for n in value):
        return None
    x, y, width, height = map(float, value)
    if x < 0 or y < 0 or width <= 0 or height <= 0 or x >= 1 or y >= 1:
        return None
    if x + width > 1.000001 or y + height > 1.000001:
        return None
    return [round(x, 6), round(y, 6), round(min(width, 1 - x), 6), round(min(height, 1 - y), 6)]


def sanitize_object(raw: Any, *, grounded: bool = False) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    label = clean_text(raw.get("label"), 120)
    if not label:
        return None
    quantity = raw.get("quantity")
    if isinstance(quantity, bool) or not isinstance(quantity, int) or not 1 <= quantity <= 999:
        quantity = None
    category = raw.get("category")
    score = raw.get("confidence")
    if not grounded or isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
        score = None
    return {
        "label": label,
        "category": category if category in CATEGORIES else "Annet",
        "description": clean_text(raw.get("description"), 600),
        "quantity": quantity,
        "brand": clean_text(raw.get("brand"), 100),
        "model": clean_text(raw.get("model"), 120),
        "visible_text": clean_text(raw.get("visible_text"), 1200),
        "confidence": round(score, 4) if score is not None else None,
        "bbox": normalized_bbox(raw.get("bbox")) if grounded else None,
        "uncertainty": clean_text(raw.get("uncertainty"), 600),
    }


def grounding_label(value: Any) -> str:
    value = clean_text(value, 48).lower()
    value = re.sub(r"\s+", " ", value).strip(" .")
    # Only a short literal noun phrase reaches the detector; no URL/syntax.
    if not re.fullmatch(r"[a-z][a-z0-9 -]{0,47}", value) or len(value.split()) > 6:
        return ""
    return value


def parse_proposals(text: str) -> list[dict[str, Any]]:
    data = parse_model_json(text)
    objects = data.get("objects")
    if not isinstance(objects, list):
        raise ContractError("missing_model_objects")
    result = []
    for raw in objects[:MAX_OBJECTS]:
        item = sanitize_object(raw)
        if item:
            item["_query"] = grounding_label(raw.get("grounding_label"))
            result.append(item)
    return result


def parse_proposal_records(text: str, *, interrupted: bool = False,
                           diagnostics: ProposalParseDiagnostics | None = None) -> tuple[list[dict[str, Any]], bool]:
    """Read independent JSON records, never repair an unfinished JSON object.

    A final {"done":true} record is required unless generation was interrupted.
    Retain at most MAX_OVERVIEW_OBJECTS observations, but still validate every
    subsequent record: the cap must not hide malformed or misplaced records.
    Omitting valid excess observations always makes the result incomplete.
    """
    counts = diagnostics if diagnostics is not None else ProposalParseDiagnostics()
    counts.reset()
    response_bytes = len(text.encode("utf-8")) if isinstance(text, str) else 0
    counts.response_bytes = min(response_bytes, MAX_JSON_BYTES + 1)
    if not isinstance(text, str) or response_bytes > MAX_JSON_BYTES:
        raise ContractError("invalid_model_json_size")
    lines = text.splitlines()
    counts.line_count = len(lines)
    result: list[dict[str, Any]] = []
    complete = False
    for index, line in enumerate(lines):
        counts.line_index = index + 1
        if not line.strip():
            continue
        if complete:
            raise ContractError("model_records_after_done")
        try:
            raw = json.loads(line, parse_constant=_reject_constant)
        except json.JSONDecodeError:
            # Only an unterminated final record at a known generation limit
            # may be discarded. Malformed complete/intermediate lines fail.
            unfinished_tail = (index == len(lines) - 1 and not text.endswith(("\n", "\r"))
                               and line.lstrip().startswith("{") and not line.rstrip().endswith("}"))
            if interrupted and unfinished_tail:
                break
            raise ContractError("invalid_model_record") from None
        except (RecursionError, ValueError):
            raise ContractError("invalid_model_record") from None
        counts.decoded_json_records += 1
        if raw == {"done": True} and isinstance(raw.get("done"), bool):
            complete = True
            continue
        if not isinstance(raw, dict) or "done" in raw:
            raise ContractError("invalid_model_record")
        item = sanitize_object(raw)
        if item is None:
            raise ContractError("invalid_model_record")
        counts.validated_objects += 1
        if len(result) >= MAX_OVERVIEW_OBJECTS:
            counts.omitted_objects += 1
            continue
        item["_query"] = grounding_label(raw.get("grounding_label"))
        result.append(item)
    if not complete and not (interrupted and result):
        raise ContractError("incomplete_model_records")
    return result, complete and counts.omitted_objects == 0


def build_output(image_id: str, objects: list[dict[str, Any]], warnings_: list[str],
                 usage: dict[str, int | float], model: str) -> dict[str, Any]:
    result = [clean for obj in objects[:MAX_OBJECTS]
              if (clean := sanitize_object(obj, grounded=True))]
    notices = [clean_text(s, 600) for s in warnings_ if clean_text(s, 600)]
    if not result:
        notices.append("Ingen sikre forslag ble funnet. Bildet må gjennomgås manuelt.")
    if len(objects) > MAX_OBJECTS:
        notices.append("Resultatet er avgrenset til 80 forslag. Kontroller bildet for flere gjenstander.")
    return {
        "schema_version": SCHEMA_VERSION,
        "image_id": valid_id(image_id),
        "objects": result,
        "warnings": list(dict.fromkeys(notices))[:19],
        "model": clean_text(model, 300),
        "usage": {k: v for k, v in usage.items() if re.fullmatch(r"[a-z_]{1,48}", k)
                  and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0},
    }


def iou(a: list[float], b: list[float]) -> float:
    overlap = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])) * max(
        0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    union = a[2] * a[3] + b[2] * b[3] - overlap
    return overlap / union if union else 0.0


def deduplicate_detections(detections: list[dict[str, Any]], threshold: float = 0.65) -> tuple[list[dict[str, Any]], bool]:
    """Return at most 80 detections and whether another unique detection was omitted."""
    result: list[dict[str, Any]] = []
    for item in sorted(detections, key=lambda d: d["score"], reverse=True):
        if any(old["query"] == item["query"] and iou(old["bbox"], item["bbox"]) >= threshold for old in result):
            continue
        if len(result) >= MAX_OBJECTS:
            return result, True
        result.append(item)
    return result, False
