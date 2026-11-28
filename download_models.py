"""Explicit local prefetch utility; never used by the framework-only image build."""
from huggingface_hub import snapshot_download

from contract import DINO_MODEL, DINO_REVISION, QWEN_MODEL, QWEN_REVISION

for repo, revision in ((QWEN_MODEL, QWEN_REVISION), (DINO_MODEL, DINO_REVISION)):
    snapshot_download(
        repo_id=repo, revision=revision,
        allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt", "*.model", "LICENSE*", "NOTICE*", "README.md"],
    )

# Check processor/tokenizer completeness for this explicit local prefetch.
from transformers import AutoProcessor

for repo, revision in ((QWEN_MODEL, QWEN_REVISION), (DINO_MODEL, DINO_REVISION)):
    AutoProcessor.from_pretrained(repo, revision=revision, local_files_only=True, trust_remote_code=False)
