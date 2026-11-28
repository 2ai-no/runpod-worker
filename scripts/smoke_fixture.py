"""Generate an offline synthetic /run payload. Never submits or retries a job."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageDraw
from contract import QWEN_MODEL, SCHEMA_VERSION
from deployment import descriptor


def fixture(job_id: str, image_id: str) -> dict:
    from contract import valid_id
    valid_id(job_id)
    valid_id(image_id)
    image = Image.new("RGB", (512, 384), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((90, 100, 230, 270), fill="#4488aa")
    draw.ellipse((280, 170, 400, 290), fill="#cc7755")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    image.close()
    raw = buffer.getvalue()
    return {
        "input": {
            "pipeline_version": SCHEMA_VERSION,
            "job_id": job_id,
            "image_id": image_id,
            "image_sha256": hashlib.sha256(raw).hexdigest(),
            "model": QWEN_MODEL,
            "image_base64": base64.b64encode(raw).decode("ascii"),
            "image_mime": "image/png",
        },
        "policy": {
            "executionTimeout": descriptor()["recipe"]["executionTimeoutMs"],
            "ttl": descriptor()["recipe"]["jobTtlMs"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    token = uuid.uuid4().hex
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(fixture("smoke-" + token, "smoke-image-" + token), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
