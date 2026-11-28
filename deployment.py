"""Public, CPU-only worker description. Never inspect runtime credentials."""
from __future__ import annotations

import json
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
    import os
    if build_info()["modelsBaked"]:
        # A baked release must use its pinned local files, never fall back to a
        # model download on a paid worker when the cache is missing/overmounted.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


def validate_gpu(torch) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("unsupported_gpu_configuration")
    capability = ".".join(map(str, torch.cuda.get_device_capability(0)))
    if capability not in descriptor()["supportedComputeCapabilities"]:
        # cu126 is not a Blackwell image. Fail before downloading/loading models.
        raise RuntimeError("unsupported_gpu_configuration")
