"""Optional Docker build step. This file is NOT executed by the CPU tests."""
from huggingface_hub import snapshot_download

from contract import DINO_MODEL, DINO_REVISION, QWEN_MODEL, QWEN_REVISION

for repo, revision in ((QWEN_MODEL, QWEN_REVISION), (DINO_MODEL, DINO_REVISION)):
    snapshot_download(
        repo_id=repo, revision=revision,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "LICENSE*", "README.md"],
    )
