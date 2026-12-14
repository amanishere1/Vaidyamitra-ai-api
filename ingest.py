"""
ingest.py — VaidyaMitra corpus ingestion pipeline
==================================================
Loads data/samhita_corpus.json, generates multilingual-e5-small embeddings,
and upserts everything into a local Qdrant embedded database with full Diagnostic,
Examination & Red-Flag Triage CDSS metadata:
  (id, vyadhi_name, sanskrit_name, pratyatma_lakshana, pradhana_dosha,
   samhita, sthana, adhyaya, shloka_no, shloka_text, samhita_perspectives,
   lakshanas, subtypes_summary, modern_markers, examinations,
   is_asadhya, asadhya_note, emergency_red_flags).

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
from pathlib import Path

# Prevent OpenBLAS/OpenMP memory allocation errors on Windows & force 100% offline HuggingFace Hub checks
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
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


def normalize_samhita_perspectives(entry: dict) -> dict:
    """
    Ensure every Vyadhi returns structured samhita_perspectives for
    charaka, sushruta, and madhava_nidana without breaking older entries.
    """
    existing = entry.get("samhita_perspectives")
    if isinstance(existing, dict) and existing:
        out = {}
        for key in ("charaka", "sushruta", "madhava_nidana"):
            raw = existing.get(key)
            if isinstance(raw, dict):
                out[key] = {
                    "available": bool(raw.get("available", True)),
                    "citation": raw.get("citation", "Not in current PDF extract"),
                    "shloka": raw.get("shloka", "Not in current PDF extract"),
                    "clinical_focus": raw.get("clinical_focus", "Not detailed in current corpus entry."),
                }
            else:
                out[key] = {
                    "available": False,
                    "citation": "Not in current PDF extract",
                    "shloka": "Not in current PDF extract",
                    "clinical_focus": "Not detailed in current corpus entry.",
                }
        return out

    # Graceful fallback mapping from legacy samhita_references
    legacy = entry.get("samhita_references") or {}
    fallback_citation = entry.get("citation", "Classical Samhita")
    fallback_shloka = entry.get("shloka_text", "Not in current PDF extract")

    def _from_legacy(legacy_key: str, default_label: str) -> dict:
        ref = legacy.get(legacy_key)
        if isinstance(ref, dict):
            cit_parts = [ref.get("text", default_label), ref.get("sthana", ""), ref.get("adhyaya", ""), ref.get("verse", "")]
            citation = ", ".join(p for p in cit_parts if p)
            return {
                "available": True,
                "citation": citation or fallback_citation,
                "shloka": ref.get("shloka") or fallback_shloka,
                "clinical_focus": f"Classical diagnostic & clinical nidana features documented in {default_label}.",
            }
        return {
            "available": False,
            "citation": "Not in current PDF extract",
            "shloka": "Not in current PDF extract",
            "clinical_focus": f"Not detailed separately in legacy entry ({default_label}).",
        }

    return {
        "charaka": _from_legacy("charaka", "Charaka Samhita"),
        "sushruta": _from_legacy("sushruta", "Sushruta Samhita"),
        "madhava_nidana": _from_legacy("madhava", "Madhava Nidana"),
    }


def _flatten_subtypes(subtypes_summary: dict | list | str) -> str:
    if isinstance(subtypes_summary, dict):
        parts = []
        for k, v in subtypes_summary.items():
            if isinstance(v, list):
                parts.append(f"{k}: " + ", ".join(str(x) for x in v))
            else:
                parts.append(f"{k}: {v}")
        return "; ".join(parts)
    if isinstance(subtypes_summary, list):
        return "; ".join(str(x) for x in subtypes_summary)
    return str(subtypes_summary or "")


def build_passage(entry: dict) -> str:
    """
    Build a rich text passage for embedding.
    intfloat/e5 models expect 'passage: <text>' prefix for indexing documents.
    """
    vyadhi     = entry.get("vyadhi_name", "")
    sanskrit   = entry.get("sanskrit_name", "")
    pratyatma  = entry.get("pratyatma_lakshana", "")
    dosha      = entry.get("pradhana_dosha", "")
    lakshanas  = "; ".join(entry.get("lakshanas", []))
    markers    = "; ".join(entry.get("modern_markers", []))
    subtypes   = _flatten_subtypes(entry.get("subtypes_summary", {}))
    red_flags  = "; ".join(entry.get("emergency_red_flags", []))
    shloka     = entry.get("shloka_text", "") or pratyatma

    perspectives = normalize_samhita_perspectives(entry)
    persp_text = " ".join(
        p.get("clinical_focus", "")
        for p in perspectives.values()
        if p.get("available")
    )

    passage = (
        f"Vyadhi: {vyadhi} ({sanskrit}). "
        f"Pratyatma Lakshana: {pratyatma}. "
        f"Dosha-Dushya: {dosha}. "
        f"Lakshanas: {lakshanas}. "
        f"Subtypes: {subtypes}. "
        f"Modern markers: {markers}. "
        f"Samhita Perspectives: {persp_text}. "
        f"Red Flags: {red_flags}. "
        f"Shloka: {shloka}"
    )
    return f"passage: {passage}"


def embed_passages(texts: list[str], model_name: str):
    """Return numpy array of embeddings using sentence-transformers."""
    from sentence_transformers import SentenceTransformer

    log.info("Loading embedding model on CPU (offline): %s", model_name)
    try:
        model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
    except Exception:
        model = SentenceTransformer(model_name, device="cpu")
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

    # 4. Upsert points with full Diagnosis, Examination & Triage metadata
    points = []
    for idx, (entry, vector) in enumerate(zip(corpus, vectors)):
        perspectives = normalize_samhita_perspectives(entry)
        charaka_cit = perspectives.get("charaka", {}).get("citation", "")
        charaka_shloka = perspectives.get("charaka", {}).get("shloka", "")

        samhita_str = entry.get("samhita") or ", ".join(
            name for key, name in [
                ("charaka", "Charaka Samhita"),
                ("sushruta", "Sushruta Samhita"),
                ("madhava_nidana", "Madhava Nidana"),
            ]
            if perspectives.get(key, {}).get("available")
        )
        citation_str = entry.get("citation") or charaka_cit or samhita_str
        shloka_text = entry.get("shloka_text") or entry.get("pratyatma_lakshana") or charaka_shloka

        payload = {
            "id":                   entry.get("id", f"vyadhi_{idx:03d}"),
            "vyadhi_name":          entry.get("vyadhi_name", ""),
            "sanskrit_name":        entry.get("sanskrit_name", ""),
            "pratyatma_lakshana":   entry.get("pratyatma_lakshana", ""),
            "pradhana_dosha":       entry.get("pradhana_dosha", ""),
            "samhita":              samhita_str,
            "sthana":               entry.get("sthana", ""),
            "adhyaya":              entry.get("adhyaya", ""),
            "shloka_no":            entry.get("shloka_no", ""),
            "shloka_text":          shloka_text,
            "samhita_perspectives": json.dumps(perspectives, ensure_ascii=False),
            "samhita_references":   json.dumps(entry.get("samhita_references", {}), ensure_ascii=False),
            "lakshanas":            entry.get("lakshanas", []),
            "subtypes_summary":     json.dumps(entry.get("subtypes_summary", {}), ensure_ascii=False),
            "modern_markers":       entry.get("modern_markers", []),
            "examinations":         json.dumps(entry.get("examinations", {}), ensure_ascii=False),
            "is_asadhya":           bool(entry.get("is_asadhya", False)),
            "asadhya_note":         entry.get("asadhya_note", ""),
            "emergency_red_flags":  entry.get("emergency_red_flags", []),
            "citation":             citation_str,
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
    parser.add_argument("--collection",  default=COLLECTION_NAME,      help="Qdrant collection name")
    parser.add_argument("--model",       default=EMBED_MODEL,          help="HuggingFace embedding model ID")
    parser.add_argument("--dim",         default=EMBED_DIM, type=int,  help="Embedding dimension")
    args = parser.parse_args()

    ingest(
        corpus_path = args.corpus,
        qdrant_path = args.qdrant_path,
        collection  = args.collection,
        embed_model = args.model,
        embed_dim   = args.dim,
    )
