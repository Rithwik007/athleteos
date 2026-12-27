# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 ATHLETEOS_MODEL_CACHE_DIR=/opt/models ATHLETEOS_HOME=/app
WORKDIR /app

COPY pyproject.toml README.md requirements.lock.txt ./
COPY src ./src
RUN pip install -c requirements.lock.txt .

# Bake the ONNX models into the image so cold starts don't download anything.
RUN python -c "from fastembed import TextEmbedding, SparseTextEmbedding; \
from fastembed.rerank.cross_encoder import TextCrossEncoder; \
from athleteos.config import Settings as S; s=S(); \
TextEmbedding(s.dense_model, cache_dir='/opt/models'); SparseTextEmbedding(s.sparse_model, cache_dir='/opt/models'); \
TextCrossEncoder(s.rerank_model, cache_dir='/opt/models')"

COPY data ./data
COPY evals ./evals
RUN useradd --create-home app && mkdir -p /app/var && chown -R app /app/var /opt/models
USER app
# Prebuild the SQLite DB and search index into the image: cold starts (e.g. a free instance waking up)
# skip the ~45 s embedding step. The runtime still rebuilds if the data fingerprint ever differs.
RUN python -m athleteos ingest
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:%s/api/health' % __import__('os').environ.get('PORT','8000')).status==200 else 1)"
CMD ["sh", "-c", "uvicorn athleteos.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers"]
