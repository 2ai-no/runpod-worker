FROM python:3.11-slim-bookworm AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/models \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    TOKENIZERS_PARALLELISM=false \
    RUNPOD_DEBUG_LEVEL=ERROR

WORKDIR /app

# This stage can run on a CPU without downloading torch or model weights.
FROM base AS tests
COPY requirements-test.txt ./
RUN python -m pip install -r requirements-test.txt
COPY contract.py engine.py handler.py download_models.py deployment.py ./
COPY deployment/ ./deployment/
COPY scripts/ ./scripts/
COPY Dockerfile ./
COPY tests/ ./tests/
RUN python -m unittest discover -s tests -v

FROM base AS runtime

# CUDA runtime libraries come with the PyTorch wheels. The host supplies the
# NVIDIA driver; RunPod exposes it to the container through NVIDIA's runtime.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    SAKORA_CALLBACK_MODE=cloudflare \
    SAKORA_ORIGIN=https://sakora.no \
    ENABLE_GROUNDING=1 \
    ENABLE_TILES=0 \
    VERIFY_CROPS_MAX=2 \
    MAX_NEW_TOKENS=3072 \
    BOX_THRESHOLD_PERCENT=35 \
    WORKER_TIMEOUT_SECONDS=145 \
    MODEL_STARTUP_TIMEOUT_SECONDS=900

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install torch==2.7.1 torchvision==0.22.1 \
        --index-url https://download.pytorch.org/whl/cu126 \
    && python -m pip install -r requirements.txt \
    && python -m pip check

# Depending on the tests stage makes every runtime build run the CPU suite.
COPY --from=tests /app/contract.py /app/engine.py /app/handler.py /app/download_models.py /app/deployment.py ./
COPY --from=tests /app/deployment/ ./deployment/
COPY LICENSE_NOTES.md ./
RUN python -c "import runpod, torch, torchvision; from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, Qwen3VLForConditionalGeneration; import handler, engine"

ARG BAKE_MODELS=0
ARG SOURCE_COMMIT
LABEL org.opencontainers.image.source="https://github.com/2ai-no/runpod-worker" \
      org.opencontainers.image.revision=$SOURCE_COMMIT
RUN mkdir -p "$HF_HOME" \
    && case "$BAKE_MODELS" in \
        0) ;; \
        1) HF_HUB_DISABLE_XET=1 python download_models.py ;; \
        *) echo 'BAKE_MODELS must be 0 or 1' >&2; exit 1 ;; \
    esac
RUN python -c "import json,os,re; commit=os.environ.get('SOURCE_COMMIT',''); assert not commit or re.fullmatch('[0-9a-f]{40}',commit); json.dump({'sourceCommit':commit or None,'modelsBaked':os.environ['BAKE_MODELS']=='1'},open('build-info.json','w'))"
RUN python handler.py --describe

CMD ["python", "-u", "handler.py", "--rp_log_level", "ERROR"]
