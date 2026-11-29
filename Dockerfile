# ==============================================================================
# VaidyaMitra-AI — Production Backend Dockerfile
# Self-contained Ayurvedic CDSS engine with pre-indexed Qdrant vector database
# ==============================================================================
FROM python:3.11-slim

# Prevent Python from writing .pyc files and enable unbuffered output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    QDRANT_PATH=/app/backend/qdrant_db \
    QDRANT_COLLECTION=samhita_vyadhis \
    CORPUS_PATH=/app/backend/data/samhita_corpus.json \
    EMBED_MODEL=intfloat/multilingual-e5-small \
    EMBED_DIM=384 \
    OLLAMA_BASE_URL=http://localhost:11434 \
    OLLAMA_MODEL=ayurparam:2.9b

# Install system dependencies (curl for container healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/backend

# Install Python dependencies first for optimal Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy backend source code and classical Samhita corpus
COPY . .

# Pre-build and populate local Qdrant database during Docker image build
# This ensures zero cold-start delay and no runtime embedding download
RUN python ingest.py --corpus ./data/samhita_corpus.json --qdrant-path ./qdrant_db

# Expose production port
EXPOSE 8000

# Health check to ensure API is responsive and Qdrant index is loaded
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

# Launch production ASGI server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
