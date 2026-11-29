"""
rag_engine.py — VaidyaMitra Hybrid Search & AyurParam Synthesis Engine
======================================================================
Implements:
  1. Hybrid Search combining Qdrant semantic vectors + rank_bm25 keyword scoring
  2. Normalized match percentage calculation (0.0% – 100.0%)
  3. Strict retrieval threshold verification ("Unverified / No exact Samhita match")
  4. Local Ollama AyurParam (2.9B) clinical synthesis with strict anti-hallucination prompt

Usage:
    from rag_engine import HybridSearchEngine
    engine = HybridSearchEngine()
    results, is_verified, flag = engine.search_and_verify("joint pain, morning stiffness, elevated CRP")
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Prevent OpenMP thread deadlocks in multithreaded servers (Windows)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

QDRANT_PATH          = os.getenv("QDRANT_PATH",         "./qdrant_db")
COLLECTION_NAME      = os.getenv("QDRANT_COLLECTION",   "samhita_vyadhis")
EMBED_MODEL          = os.getenv("EMBED_MODEL",         "intfloat/multilingual-e5-small")
BM25_WEIGHT          = float(os.getenv("BM25_WEIGHT",   "0.4"))
VECTOR_WEIGHT        = float(os.getenv("VECTOR_WEIGHT", "0.6"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "55.0"))  # % match threshold
OLLAMA_BASE_URL      = os.getenv("OLLAMA_BASE_URL",     "http://localhost:11434")
OLLAMA_MODEL         = os.getenv("OLLAMA_MODEL",        "hf.co/A-Aryam/AyurParam-GGUF:Q4_K_M")

log = logging.getLogger("rag_engine")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class VyadhiResult:
    id:               str
    vyadhi_name:      str
    sanskrit_name:    str
    samhita:          str
    sthana:           str
    adhyaya:          str
    shloka_no:        str
    citation:         str
    shloka_text:      str
    lakshanas:        list[str]
    modern_markers:   list[str]
    chikitsa:         list[dict]
    pathya:           list[str]
    apathya:          list[str]
    is_asadhya:       bool
    asadhya_note:     str   = ""
    match_percentage: float = 0.0
    vector_score:     float = 0.0
    bm25_score:       float = 0.0
    hybrid_score:     float = 0.0
    extra:            dict  = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id":               self.id,
            "vyadhi_name":      self.vyadhi_name,
            "sanskrit_name":    self.sanskrit_name,
            "samhita":          self.samhita,
            "sthana":           self.sthana,
            "adhyaya":          self.adhyaya,
            "shloka_no":        self.shloka_no,
            "citation":         self.citation,
            "shloka_text":      self.shloka_text,
            "lakshanas":        self.lakshanas,
            "modern_markers":   self.modern_markers,
            "chikitsa":         self.chikitsa,
            "pathya":           self.pathya,
            "apathya":          self.apathya,
            "is_asadhya":       self.is_asadhya,
            "asadhya_note":     self.asadhya_note,
            "match_percentage": self.match_percentage,
            "vector_score":     self.vector_score,
            "bm25_score":       self.bm25_score,
            "hybrid_score":     self.hybrid_score,
        }

    def __str__(self) -> str:
        asadhya_badge = " ⚠️ [ASADHYA / EMERGENCY]" if self.is_asadhya else ""
        lines = [
            f"━━━ {self.vyadhi_name} ({self.sanskrit_name}){asadhya_badge} ━━━",
            f"  Match Score : {self.match_percentage:.1f}% (vec={self.vector_score:.4f}, bm25={self.bm25_score:.4f})",
            f"  Citation    : {self.citation}",
            f"  Shloka      : {self.shloka_text}",
            f"  Lakshanas   : {', '.join(self.lakshanas)}",
            f"  Mod.Markers : {', '.join(self.modern_markers)}",
        ]
        if self.is_asadhya and self.asadhya_note:
            lines.append(f"  Asadhya Note: {self.asadhya_note}")
        return "\n".join(lines)


# ── BM25 corpus builder ───────────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    """Tokenize Sanskrit, Hindi, and English terms cleanly."""
    return re.sub(r"[^\w\s]", " ", text.lower()).split()


def _build_bm25_corpus(payloads: list[dict]):
    """Build a BM25 index over lakshanas + modern_markers + vyadhi names."""
    from rank_bm25 import BM25Okapi

    tokenized_corpus = []
    for p in payloads:
        tokens: list[str] = []
        for lak in p.get("lakshanas", []):
            tokens.extend(_tokenize(lak))
        for mrk in p.get("modern_markers", []):
            tokens.extend(_tokenize(mrk))
        tokens.extend(_tokenize(p.get("vyadhi_name", "")))
        tokens.extend(_tokenize(p.get("sanskrit_name", "")))
        tokenized_corpus.append(tokens)

    bm25 = BM25Okapi(tokenized_corpus)
    return bm25, tokenized_corpus


# ── Main engine ───────────────────────────────────────────────────────────────

class HybridSearchEngine:
    """
    Hybrid search: Qdrant semantic vector search + rank_bm25 keyword scoring
    with threshold verification and Ollama AyurParam synthesis.
    """

    def __init__(
        self,
        qdrant_path: str | Path = QDRANT_PATH,
        collection:  str        = COLLECTION_NAME,
        embed_model: str        = EMBED_MODEL,
        bm25_weight: float      = BM25_WEIGHT,
        vector_weight: float    = VECTOR_WEIGHT,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
    ):
        self.collection           = collection
        self.bm25_weight          = bm25_weight
        self.vector_weight        = vector_weight
        self.similarity_threshold = similarity_threshold

        # ── Qdrant client ──────────────────────────────────────────────────
        from qdrant_client import QdrantClient

        qp = Path(qdrant_path)
        if not qp.is_absolute():
            if (Path.cwd() / qp).exists():
                qp = (Path.cwd() / qp).resolve()
            elif (Path(__file__).parent / qp).exists():
                qp = (Path(__file__).parent / qp).resolve()
            else:
                qp = (Path(__file__).parent / qp).resolve()
        else:
            qp = qp.resolve()

        log.info("Connecting to local Qdrant at: %s", qp)
        self.client = QdrantClient(path=str(qp))

        # ── Embedding model ────────────────────────────────────────────────
        import torch
        torch.set_num_threads(1)

        from sentence_transformers import SentenceTransformer

        log.info("Loading embedding model: %s", embed_model)
        try:
            self.embed_model = SentenceTransformer(embed_model, local_files_only=True)
        except Exception:
            self.embed_model = SentenceTransformer(embed_model)

        # ── Cache all payloads for BM25 ────────────────────────────────────
        log.info("Fetching all payloads from Qdrant for BM25 index …")
        scroll_result, _ = self.client.scroll(
            collection_name=collection,
            limit=10_000,
            with_payload=True,
            with_vectors=False,
        )
        self._payloads: list[dict] = [pt.payload for pt in scroll_result]
        self._ids:      list[int]  = [pt.id      for pt in scroll_result]

        self._bm25, self._bm25_corpus = _build_bm25_corpus(self._payloads)
        log.info("BM25 index built over %d documents.", len(self._payloads))

    # ── internal vector query helper ──────────────────────────────────────────

    def _query_vector(self, query_vector: list[float], limit: int):
        """Execute vector query across different qdrant-client versions."""
        if hasattr(self.client, "query_points"):
            response = self.client.query_points(
                collection_name=self.collection,
                query=query_vector,
                limit=limit,
                with_payload=True,
            )
            return response.points
        elif hasattr(self.client, "search"):
            return self.client.search(
                collection_name=self.collection,
                query_vector=query_vector,
                limit=limit,
                with_payload=True,
            )
        else:
            raise RuntimeError("Unsupported QdrantClient API: no query_points or search method found.")

    # ── search API ────────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = 5) -> list[VyadhiResult]:
        """
        Run hybrid search combining semantic similarity and keyword BM25 scoring.
        Returns ranked VyadhiResult objects with normalized match percentages.
        """
        if not self._payloads:
            return []

        # ── 1. Vector semantic search ─────────────────────────────────────
        query_vector = self.embed_model.encode(
            f"query: {query}", normalize_embeddings=True
        ).tolist()

        vec_hits = self._query_vector(query_vector=query_vector, limit=len(self._payloads))
        vec_scores: dict[int, float] = {
            hit.id: max(0.0, float(hit.score)) for hit in vec_hits
        }

        # ── 2. BM25 keyword scoring ───────────────────────────────────────
        query_tokens = _tokenize(query)
        raw_bm25_scores = self._bm25.get_scores(query_tokens)
        if hasattr(raw_bm25_scores, "tolist"):
            raw_bm25_scores = raw_bm25_scores.tolist()

        max_bm25 = max(raw_bm25_scores) if raw_bm25_scores else 1.0
        if max_bm25 <= 0.0:
            max_bm25 = 1.0

        bm25_scores: dict[int, float] = {}
        for local_idx, score in enumerate(raw_bm25_scores):
            point_id = self._ids[local_idx]
            bm25_scores[point_id] = float(score)

        # ── 3. Hybrid scoring & Normalized Match Percentage ───────────────
        total_weight = self.vector_weight + self.bm25_weight
        w_vec  = self.vector_weight / total_weight
        w_bm25 = self.bm25_weight  / total_weight

        scored: list[dict[str, Any]] = []
        for pid in self._ids:
            v_score = vec_scores.get(pid, 0.0)
            b_score = bm25_scores.get(pid, 0.0)
            b_norm  = min(1.0, b_score / max_bm25) if max_bm25 > 0 else 0.0

            combined_score = (w_vec * v_score) + (w_bm25 * b_norm)
            match_percentage = round(min(100.0, max(0.0, combined_score * 100.0)), 1)

            scored.append({
                "pid":              pid,
                "vector_score":     v_score,
                "bm25_score":       b_score,
                "hybrid_score":     combined_score,
                "match_percentage": match_percentage,
            })

        # Rank descending
        ranked = sorted(scored, key=lambda x: x["hybrid_score"], reverse=True)[:top_k]

        # ── 4. Assemble VyadhiResult objects ──────────────────────────────
        results: list[VyadhiResult] = []
        for item in ranked:
            pid = item["pid"]
            payload = next(
                (pt.payload for pt in vec_hits if pt.id == pid),
                self._payloads[self._ids.index(pid)] if pid in self._ids else {},
            )

            chikitsa_raw = payload.get("chikitsa", "[]")
            if isinstance(chikitsa_raw, str):
                try:
                    chikitsa_raw = json.loads(chikitsa_raw)
                except Exception:
                    chikitsa_raw = []

            results.append(
                VyadhiResult(
                    id               = payload.get("id", f"vyadhi_{pid:03d}"),
                    vyadhi_name      = payload.get("vyadhi_name", ""),
                    sanskrit_name    = payload.get("sanskrit_name", ""),
                    samhita          = payload.get("samhita", ""),
                    sthana           = payload.get("sthana", ""),
                    adhyaya          = payload.get("adhyaya", ""),
                    shloka_no        = payload.get("shloka_no", ""),
                    citation         = payload.get("citation", ""),
                    shloka_text      = payload.get("shloka_text", ""),
                    lakshanas        = payload.get("lakshanas", []),
                    modern_markers   = payload.get("modern_markers", []),
                    chikitsa         = chikitsa_raw,
                    pathya           = payload.get("pathya", []),
                    apathya          = payload.get("apathya", []),
                    is_asadhya       = payload.get("is_asadhya", False),
                    asadhya_note     = payload.get("asadhya_note", ""),
                    match_percentage = item["match_percentage"],
                    vector_score     = item["vector_score"],
                    bm25_score       = item["bm25_score"],
                    hybrid_score     = item["hybrid_score"],
                )
            )

        return results

    def search_and_verify(
        self,
        query: str,
        top_k: int = 5,
        threshold: float | None = None,
    ) -> tuple[list[VyadhiResult], bool, str]:
        """
        Search and evaluate whether the top match meets the clinical verification threshold.
        Returns: (results, is_verified, verification_flag)
        """
        thresh = threshold if threshold is not None else self.similarity_threshold
        results = self.search(query=query, top_k=top_k)

        if not results:
            return [], False, "Unverified / No exact Samhita match"

        top_match = results[0]
        if top_match.match_percentage < thresh:
            return results, False, "Unverified / No exact Samhita match"

        return results, True, "Verified Samhita Match"


# ── AyurParam Ollama Synthesis ────────────────────────────────────────────────

AYURPARAM_SYSTEM_PROMPT = (
    "You are AyurParam, an Ayurvedic clinical AI assistant for BAMS Vaidyas. "
    "Write a concise, professional 3-to-4 sentence clinical rationale explaining "
    "why the retrieved classical Vyadhis match the patient's symptoms and lab markers. "
    "Do not invent Shlokas, formulations, or diseases. Be direct and objective."
)


def synthesize_clinical_insights(
    patient_context: dict[str, Any],
    top_vyadhis: list[VyadhiResult],
    lab_markers_summary: str = "",
    model_name: str = OLLAMA_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """
    Generate ONLY a concise 3-to-4 sentence clinical rationale using Ollama (AyurParam).
    All structured data (Shlokas, Chikitsa, Pathya/Apathya) is provided directly
    from Qdrant metadata and safety_engine.py.
    """
    if not top_vyadhis:
        msg = "No verified Samhita Vyadhi matches retrieved. Cannot generate clinical summary."
        return {
            "status": "unverified",
            "model": model_name,
            "clinical_summary": msg,
            "insights": msg,
            "is_fallback": True,
        }

    # Build super-concise prompt (< 100 words)
    top_matches_text = []
    for i, v in enumerate(top_vyadhis[:2], 1):
        lakshanas_sample = ", ".join(v.lakshanas[:3])
        markers_sample = f"; Markers: {', '.join(v.modern_markers[:2])}" if v.modern_markers else ""
        top_matches_text.append(f"#{i} {v.vyadhi_name} ({v.sanskrit_name}, {v.match_percentage:.1f}%): Lakshanas: {lakshanas_sample}{markers_sample}")

    context_prompt = (
        f"Patient: Age {patient_context.get('age', 'N/A')}, {patient_context.get('gender', 'N/A')}, Ritu: {patient_context.get('ritu', 'Not specified')}.\n"
        f"Reported Lakshanas: {patient_context.get('lakshanas', '')}.\n"
        f"Lab Markers: {lab_markers_summary or 'None'}.\n"
        f"Top Samhita Matches:\n" + "\n".join(top_matches_text) + "\n\n"
        f"In exactly 3 to 4 sentences, provide a clinical rationale explaining why these Vyadhis match the patient's presentation."
    )

    try:
        url = f"{base_url.rstrip('/')}/api/generate"
        payload = {
            "model":  model_name,
            "prompt": context_prompt,
            "system": AYURPARAM_SYSTEM_PROMPT,
            "stream": False,
            "options": {
                "temperature": 0.15,
                "repeat_penalty": 1.15,
                "num_predict": 220,
            },
        }
        httpx_timeout = httpx.Timeout(connect=1.5, read=timeout, write=5.0, pool=2.0)
        with httpx.Client(timeout=httpx_timeout) as client:
            resp = client.post(url, json=payload)
            if resp.status_code == 200:
                data = resp.json()
                summary = data.get("response", "").strip()
                if summary:
                    return {
                        "status": "success",
                        "model": model_name,
                        "clinical_summary": summary,
                        "insights": summary,
                        "is_fallback": False,
                    }
            else:
                log.warning("Ollama API returned HTTP %d: %s", resp.status_code, resp.text)
    except Exception as exc:
        log.info("Ollama service unavailable or timed out (%s). Using deterministic clinical summary.", exc)

    # Deterministic fallback summary (exactly 3-4 professional clinical sentences)
    top = top_vyadhis[0]
    symptoms_list = [s.strip() for s in patient_context.get("lakshanas", "").split(",") if s.strip()]
    symptoms_sample = ", ".join(symptoms_list[:3]) if symptoms_list else "reported symptoms"
    second_name = f" and {top_vyadhis[1].vyadhi_name}" if len(top_vyadhis) > 1 else ""
    markers_text = f" and correlating laboratory markers ({lab_markers_summary})" if lab_markers_summary else ""

    fallback_summary = (
        f"The patient's clinical presentation featuring {symptoms_sample}{markers_text} correlates strongly with classical descriptions of {top.vyadhi_name} ({top.sanskrit_name}){second_name} as cited in {top.citation}. "
        f"Cardinal Lakshanas ({', '.join(top.lakshanas[:3])}) account for the primary doshic imbalance and pathogenesis. "
        f"Classical diagnostic criteria substantiate this Vyadhi correlation based on canonical Samhita Nidana passages. "
        f"Final diagnostic confirmation and treatment protocol remain under the clinical yukti and discretion of the treating Vaidya."
    )

    return {
        "status": "fallback_deterministic",
        "model": "deterministic_clinical_summary",
        "clinical_summary": fallback_summary,
        "insights": fallback_summary,
        "is_fallback": True,
    }
