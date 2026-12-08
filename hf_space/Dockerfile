FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    HF_HOME=/tmp/hf_cache \
    PRELUDE_DEVICE=cpu \
    PORT=7860

RUN useradd -m -u 1000 user
WORKDIR /app

COPY pyproject.toml /app/pyproject.toml
COPY prelude_decision /app/prelude_decision

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir \
      "transformers>=5.0" \
      "safetensors>=0.4" \
      "sentencepiece>=0.2" \
      "protobuf>=4.25" \
      "huggingface-hub>=0.25" \
      "pydantic>=2.7" \
      "fastapi>=0.115" \
      "uvicorn>=0.30" \
      "numpy>=1.26" && \
    pip install --no-cache-dir --no-deps -e /app

COPY app.py /app/app.py
COPY presets.json /app/presets.json
COPY static /app/static

RUN mkdir -p /tmp/hf_cache && chown -R user:user /app /tmp/hf_cache
USER user

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
