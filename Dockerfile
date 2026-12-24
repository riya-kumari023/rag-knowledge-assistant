# syntax=docker/dockerfile:1
#
# The RAG Knowledge Assistant web app, with its embedding model and (by default) the SciFact demo
# index baked in, so a container starts in seconds and needs no downloads.
#
#   docker build -t rag-assistant .                              # with the SciFact demo index
#   docker build -t rag-assistant --build-arg DEMO_CORPUS=none . # empty index
#   docker run -p 8000:8000 rag-assistant

ARG PYTHON_IMAGE=python:3.12-slim

# ---- dependencies ------------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore
WORKDIR /app
COPY requirements.lock ./
RUN pip install -r requirements.lock

# ---- model and demo index ----------------------------------------------------------------------
# Copies only the modules indexing needs, so this slow layer is rebuilt only when they change.
FROM base AS indexer
ARG DEMO_CORPUS=scifact
ENV PYTHONPATH=/app/src \
    RAG_MODEL_CACHE=/data/models \
    RAG_INDEX_DIR=/data/index
COPY src/rag_assistant/__init__.py src/rag_assistant/config.py src/rag_assistant/documents.py \
     src/rag_assistant/chunking.py src/rag_assistant/embeddings.py src/rag_assistant/lexical.py \
     src/rag_assistant/vectors.py src/rag_assistant/index.py src/rag_assistant/
COPY src/rag_assistant/evaluation/__init__.py src/rag_assistant/evaluation/beir.py \
     src/rag_assistant/evaluation/
COPY scripts/build_demo_index.py scripts/
RUN python scripts/build_demo_index.py --corpus "${DEMO_CORPUS}" && mkdir -p /data/index

# ---- application -------------------------------------------------------------------------------
FROM base AS app
# What the web page says about the baked-in corpus. For DEMO_CORPUS=none, pass e.g.
# --build-arg CORPUS_NAME="our handbook" --build-arg EXAMPLE_QUESTIONS="How do I ...?|..."
ARG CORPUS_NAME="5,183 scientific abstracts (SciFact)"
ARG EXAMPLE_QUESTIONS="Does vitamin D deficiency raise the risk of multiple sclerosis?|Is ALDH1 expression linked to a worse breast cancer prognosis?|How does obesity affect the risk of type 2 diabetes?"
RUN useradd --create-home --uid 1000 app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps . && rm -rf build
COPY --from=indexer --chown=app:app /data /data

ENV RAG_MODEL_CACHE=/data/models \
    RAG_INDEX_DIR=/data/index \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    RAG_LOG_FORMAT=json \
    PORT=8000
ENV RAG_CORPUS_NAME=${CORPUS_NAME} \
    RAG_EXAMPLE_QUESTIONS=${EXAMPLE_QUESTIONS}

USER app
WORKDIR /home/app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/healthz', timeout=4)"
CMD ["sh", "-c", "exec rag-assistant serve --host 0.0.0.0 --port \"${PORT}\""]
