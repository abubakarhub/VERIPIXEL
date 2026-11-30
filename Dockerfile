FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN mkdir -p data/models \
    && curl -fsSL --retry 3 --max-time 900 \
      https://huggingface.co/1anc6/metaproof-detector/resolve/a37a3e7f3169089fa42ccb2d8a1a660b4cdceee6/detector.onnx \
      -o data/models/metaproof-v3.onnx \
    && curl -fsSL --retry 3 --max-time 900 \
      https://huggingface.co/nakas/gpttrace-cf-vit-ft-v1/resolve/207a51024ecfba7c6c1e5839cb3fdf80dc4b8ac1/onnx/model_int8.onnx \
      -o data/models/gpttrace-vit.onnx \
    && echo "b13acb7ed5f7f4e64bc5bda3a87def6be5ed0672fa41bc71a52a4ea4a1e8309f  data/models/metaproof-v3.onnx" | sha256sum -c - \
    && echo "9eeafb1e166965d02071f276effe2e054162908e9ff2896fd557a6768ca5e452  data/models/gpttrace-vit.onnx" | sha256sum -c -

COPY backend ./backend
COPY samples ./samples
EXPOSE 10000
CMD ["sh", "-c", "exec python -m uvicorn backend.main:app --host 0.0.0.0 --port \"${PORT:-10000}\""]
