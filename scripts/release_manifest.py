"""Create an unapproved RP-01 candidate after CI verifies the image attestation.

This command checks the subject binding, NOT its cryptographic signature. The
release workflow verifies signatures with gh first; Sakora must verify again at
admission. No candidate is automatically GPU-verified or approved for serving.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deployment import descriptor

IMAGE_NAME = "ghcr.io/2ai-no/runpod-worker"


def candidate(image: str, commit: str, bundle: bytes, cpu_evidence: str) -> dict:
    if not re.fullmatch(re.escape(IMAGE_NAME) + r"@sha256:[0-9a-f]{64}", image):
        raise ValueError("immutable_worker_image_required")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("source_commit_required")
    if not re.fullmatch(r"https://github\.com/2ai-no/runpod-worker/actions/runs/[0-9]+/attempts/[0-9]+", cpu_evidence):
        raise ValueError("cpu_workflow_evidence_required")
    # actions/attest-build-provenance emits one Sigstore bundle JSON file.
    statement = json.loads(base64.b64decode(json.loads(bundle)["dsseEnvelope"]["payload"], validate=True))
    expected = {"name": IMAGE_NAME, "digest": {"sha256": image.split("@sha256:")[1]}}
    if statement.get("predicateType") != "https://slsa.dev/provenance/v1" or expected not in statement.get("subject", []):
        raise ValueError("attestation_subject_mismatch")
    spec = descriptor()
    return {
        "schemaVersion": "sakora.release-candidate.v1",
        "admission": "required",
        "modelsBaked": False,
        "release": {
            # Digest identity makes a rebuild of the same commit a new release.
            "releaseId": "sakora-" + image.split("@sha256:")[1],
            "image": image,
            "sourceRepository": spec["sourceRepository"],
            "sourceCommit": commit,
            "provenanceDigest": "sha256:" + hashlib.sha256(bundle).hexdigest(),
            "workerContractVersion": spec["workerContractVersion"],
            "pipelineVersion": spec["pipelineVersion"],
            "modelRevisions": spec["modelRevisions"],
            "minCudaVersion": spec["minCudaVersion"],
            "minimumVramGb": spec["minimumVramGb"],
            "minimumDiskGb": spec["minimumDiskGb"],
            "recipeIds": [spec["recipe"]["recipeId"]],
            "cpuVerification": {"passedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "evidenceId": cpu_evidence},
            "gpuVerification": None,
        },
        "worker": spec,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--cpu-evidence", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = candidate(args.image, args.commit, args.bundle.read_bytes(), args.cpu_evidence)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
