"""
ingest.py — VaidyaMitra corpus ingestion pipeline
==================================================
Loads data/samhita_corpus.json, generates multilingual-e5-small embeddings,
and upserts everything into a local Qdrant embedded database with full metadata:
  (id, vyadhi_name, sanskrit_name, samhita, sthana, adhyaya, shloka_no,
   shloka_text, lakshanas, modern_markers, chikitsa, pathya, apathya,
   is_asadhya, asadhya_note).

Usage:
    python backend/ingest.py
    # or from backend/:
    python ingest.py [--corpus PATH] [--qdrant-path PATH] [--collection NAME]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Prevent OpenBLAS/OpenMP memory allocation errors on Windows
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from dotenv import load_dotenv

# ── env ───────────────────────────────────────────────────────────────────────
load_dotenv(Path(__file__).parent / ".env")

CORPUS_PATH     = os.getenv("CORPUS_PATH", "../data/samhita_corpus.json")
QDRANT_PATH     = os.getenv("QDRANT_PATH", "./qdrant_db")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "samhita_vyadhis")
EMBED_MODEL     = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")
EMBED_DIM       = int(os.getenv("EMBED_DIM", "384"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ingest")


# ── helpers ───────────────────────────────────────────────────────────────────

def resolve_corpus_path(given_path: str | Path) -> Path:
    """Find samhita_corpus.json across possible relative and absolute locations."""
    candidates = [
        Path(given_path),
        Path(__file__).parent / given_path,
        Path(__file__).parent.parent / "data" / "samhita_corpus.json",
        Path(__file__).parent.parent / "samhita_corpus.json",
        Path("data/samhita_corpus.json"),
        Path("samhita_corpus.json"),
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return p.resolve()
    raise FileNotFoundError(
        f"Could not locate samhita_corpus.json in any of: {[str(c) for c in candidates]}"
    )


def build_passage(entry: dict) -> str:
    """
    Build a rich text passage for embedding.
    intfloat/e5 models expect 'passage: <text>' prefix for indexing documents.
    """
    lakshanas   = "; ".join(entry.get("lakshanas", []))
    markers     = "; ".join(entry.get("modern_markers", []))
    shloka      = entry.get("shloka_text", "")
    vyadhi      = entry.get("vyadhi_name", "")
    samhita_ref = (
        f"{entry.get('samhita','')}, "
        f"{entry.get('sthana','')}, "
        f"{entry.get('adhyaya','')}, "
        f"{entry.get('shloka_no','')}"
    )

    passage = (
        f"Vyadhi: {vyadhi}. "
        f"Lakshanas: {lakshanas}. "
        f"Modern markers: {markers}. "
        f"Shloka ({samhita_ref}): {shloka}"
    )
    return f"passage: {passage}"


def embed_passages(texts: list[str], model_name: str):
    """Return numpy array of embeddings using sentence-transformers."""
    from sentence_transformers import SentenceTransformer

    log.info("Loading embedding model: %s", model_name)
    try:
        model = SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        model = SentenceTransformer(model_name)
    log.info("Encoding %d passages …", len(texts))
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    log.info("Encoding complete — shape: %s", vectors.shape)
    return vectors


# ── main ingestion ────────────────────────────────────────────────────────────

def ingest(
    corpus_path: str | Path = CORPUS_PATH,
    qdrant_path: str | Path = QDRANT_PATH,
    collection:  str        = COLLECTION_NAME,
    embed_model: str        = EMBED_MODEL,
    embed_dim:   int        = EMBED_DIM,
):
    # 1. Load corpus
    resolved_corpus = resolve_corpus_path(corpus_path)
    log.info("Loading corpus from: %s", resolved_corpus)
    with resolved_corpus.open(encoding="utf-8") as fh:
        corpus: list[dict] = json.load(fh)
    log.info("Loaded %d vyadhi entries.", len(corpus))

    # 2. Build passages & embed
    passages = [build_passage(e) for e in corpus]
    vectors  = embed_passages(passages, embed_model)

    # 3. Init local Qdrant
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance,
        PointStruct,
        VectorParams,
    )

    qp = Path(qdrant_path)
    if not qp.is_absolute():
        qp = Path(__file__).parent / qp
    qp = qp.resolve()
    qp.mkdir(parents=True, exist_ok=True)

    log.info("Opening local Qdrant at: %s", qp)
    client = QdrantClient(path=str(qp))

    # (Re)create collection so reruns are idempotent
    existing = {c.name for c in client.get_collections().collections}
    if collection in existing:
        log.info("Collection '%s' already exists — recreating for fresh ingest.", collection)
        client.delete_collection(collection)

    client.create_collection(
        collection_name=collection,
        vectors_config=VectorParams(size=embed_dim, distance=Distance.COSINE),
    )
    log.info("Collection '%s' created (dim=%d, metric=COSINE).", collection, embed_dim)

    # 4. Upsert points with full metadata as payload
    points = []
    for idx, (entry, vector) in enumerate(zip(corpus, vectors)):
        payload = {
            "id":               entry.get("id", f"vyadhi_{idx:03d}"),
            "vyadhi_name":      entry.get("vyadhi_name", ""),
            "sanskrit_name":    entry.get("sanskrit_name", ""),
            "samhita":          entry.get("samhita", ""),
            "sthana":           entry.get("sthana", ""),
            "adhyaya":          entry.get("adhyaya", ""),
            "shloka_no":        entry.get("shloka_no", ""),
            "shloka_text":      entry.get("shloka_text", ""),
            "lakshanas":        entry.get("lakshanas", []),
            "modern_markers":   entry.get("modern_markers", []),
            "chikitsa":         json.dumps(entry.get("chikitsa", []), ensure_ascii=False),
            "pathya":           entry.get("pathya", []),
            "apathya":          entry.get("apathya", []),
            "is_asadhya":       entry.get("is_asadhya", False),
            "asadhya_note":     entry.get("asadhya_note", ""),
            # Denormalised citation string for quick display
            "citation": (
                f"{entry.get('samhita','')}, "
                f"{entry.get('sthana','')}, "
                f"{entry.get('adhyaya','')}, "
                f"{entry.get('shloka_no','')}"
            ),
        }
        points.append(
            PointStruct(id=idx, vector=vector.tolist(), payload=payload)
        )

    client.upsert(collection_name=collection, points=points)
    log.info("Upserted %d points into '%s'.", len(points), collection)

    # 5. Verify count
    info = client.get_collection(collection)
    log.info(
        "✅  Ingestion complete — %d vectors stored in collection '%s'.",
        info.points_count,
        collection,
    )
    return client


# ── CLI entry-point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VaidyaMitra corpus ingestion")
    parser.add_argument("--corpus",      default=CORPUS_PATH,          help="Path to samhita_corpus.json")
    parser.add_argument("--qdrant-path", default=QDRANT_PATH,          help="Local Qdrant storage directory")
    parser.add_argument("--collection",  default=COLLECTION_NAME,       help="Qdrant collection name")
    parser.add_argument("--model",       default=EMBED_MODEL,           help="HuggingFace embedding model ID")
    parser.add_argument("--dim",         default=EMBED_DIM, type=int,   help="Embedding dimension")
    args = parser.parse_args()

    ingest(
        corpus_path = args.corpus,
        qdrant_path = args.qdrant_path,
        collection  = args.collection,
        embed_model = args.model,
        embed_dim   = args.dim,
    )
