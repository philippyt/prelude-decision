FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PRELUDE_HOST=0.0.0.0 \
    PRELUDE_PORT=8009 \
    PRELUDE_DEVICE=cuda \
    PRELUDE_COMPILE=1 \
    PRELUDE_MAX_BATCH_SIZE=32 \
    PRELUDE_MAX_BATCH_WAIT_MS=2.0 \
    PRELUDE_CACHE_ENTRIES=32

WORKDIR /app

COPY pyproject.toml README.md /app/
COPY prelude_decision /app/prelude_decision

RUN pip install --no-cache-dir --no-deps -e . && \
    pip install --no-cache-dir \
      "transformers>=4.51.0" \
      "safetensors>=0.4.3" \
      "sentencepiece>=0.2.0" \
      "scipy>=1.11.0" \
      "numpy>=1.26.0" \
      "fastapi>=0.111.0" \
      "uvicorn>=0.30.0" \
      "pydantic>=2.7.0" \
      "httpx>=0.27.0"

EXPOSE 8009

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8009/health', timeout=3)" || exit 1

ENTRYPOINT ["python", "-m", "prelude_decision.serve"]
