# syntax=docker/dockerfile:1.7
# ML service (FastAPI + ONNX Runtime, CPU). Build context: repository root.
#   docker build -f infra/ml.Dockerfile -t rop-ml .
# The release bundle is NOT baked into the image: models/release/ and models/model_card.json are
# mounted read-only at runtime (see infra/docker-compose.yml). Missing components run in clearly
# labelled stub mode (docs/INTERFACES.md section 6). Screening support only. Not a diagnosis.
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ROP_ROOT=/repo

# libglib2.0-0 / libgl1: OpenCV runtime libraries (grad-cam pulls the non-headless wheel).
RUN apt-get update \
 && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /repo

# 1) CPU-only torch first, so the requirements below never pull the multi-GB CUDA wheels.
# 2) ml/requirements.txt pins onnxruntime-gpu; containers serve on CPU, so swap in onnxruntime
#    (same mapping as scripts/run.py cpu_requirement_line: version kept, environment marker dropped).
COPY ml/requirements.txt ml/requirements.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
 && sed -E 's/^onnxruntime-gpu([^;#]*).*$/onnxruntime\1/' ml/requirements.txt > /tmp/requirements-cpu.txt \
 && pip install -r /tmp/requirements-cpu.txt \
 && python -c "import onnxruntime as ort; print('onnxruntime', ort.__version__, ort.get_available_providers())"

COPY ml/ ml/
COPY configs/ configs/
RUN pip install --no-deps -e ml \
 && useradd --create-home --uid 10001 rop \
 && mkdir -p /repo/models /repo/data \
 && chown -R rop:rop /repo/data

USER rop
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
  CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "ropnet.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
