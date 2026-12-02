"""
rag_engine.py — VaidyaMitra Hybrid Search & AyurParam Diagnostic Synthesis Engine
================================================================================
Diagnosis, Examination & Red-Flag Triage CDSS Engine (No Chikitsa / Pathya-Apathya).

Implements:
  1. Hybrid Search combining Qdrant semantic vectors + rank_bm25 keyword scoring
  2. Graceful normalization of samhita_perspectives (Charaka, Sushruta, Madhava Nidana)
  3. Direct Python extraction of structured fields (subtypes, examinations, modern_markers,
     emergency_red_flags, and highlighted matched_lakshanas / matched_markers)
  4. Strict retrieval threshold verification ("Unverified / No exact Samhita match")
  5. Local Ollama AyurParam (2.9B) concise 3–4 line Diagnostic/Triage clinical_summary
     with options: {"temperature": 0.15, "repeat_penalty": 1.15, "num_predict": 220}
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
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "55.0"))
OLLAMA_BASE_URL      = os.getenv("OLLAMA_BASE_URL",     "http://localhost:11434")
OLLAMA_MODEL         = os.getenv("OLLAMA_MODEL",        "hf.co/A-Aryam/AyurParam-GGUF:Q4_K_M")

log = logging.getLogger("rag_engine")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

_STOPWORDS = {
    "with", "and", "the", "for", "from", "into", "over", "under", "high", "low",
    "elevated", "marked", "severe", "pain", "chronic", "acute", "disease", "disorder",
    "mild", "moderate", "normal", "abnormal", "blood", "urine", "test", "level",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_json_field(raw: Any, default: Any):
    if raw is None:
        return default
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return default
    return default


def normalize_samhita_perspectives(payload: dict[str, Any]) -> dict[str, Any]:
    """
    Guarantee structured samhita_perspectives (charaka, sushruta, madhava_nidana)
    for both new-schema (vyadhi_011) and legacy entries (vyadhi_001-vyadhi_010).
    """
    raw_persp = _parse_json_field(payload.get("samhita_perspectives"), {})
    if isinstance(raw_persp, dict) and raw_persp:
        normalized = {}
        for key in ("charaka", "sushruta", "madhava_nidana"):
            item = raw_persp.get(key)
            if isinstance(item, dict):
                normalized[key] = {
                    "available": bool(item.get("available", True)),
                    "citation": item.get("citation", "Not in current PDF extract"),
                    "shloka": item.get("shloka", "Not in current PDF extract"),
                    "clinical_focus": item.get("clinical_focus", "Not detailed in current corpus entry."),
                }
            else:
                normalized[key] = {
                    "available": False,
                    "citation": "Not in current PDF extract",
                    "shloka": "Not in current PDF extract",
                    "clinical_focus": "Not detailed in current corpus entry.",
                }
        return normalized

    # Fallback mapping from legacy samhita_references
    legacy_refs = _parse_json_field(payload.get("samhita_references"), {})
    fallback_cit = payload.get("citation", "Classical Samhita")
    fallback_shloka = payload.get("shloka_text", "Not in current PDF extract")

    def _map_legacy(leg_key: str, title: str) -> dict[str, Any]:
        ref = legacy_refs.get(leg_key)
        if isinstance(ref, dict):
            parts = [ref.get("text", title), ref.get("sthana", ""), ref.get("adhyaya", ""), ref.get("verse", "")]
            cit = ", ".join(p for p in parts if p)
            return {
                "available": True,
                "citation": cit or fallback_cit,
                "shloka": ref.get("shloka") or fallback_shloka,
                "clinical_focus": f"Classical diagnostic features and Nidana context cited in {title}.",
            }
        return {
            "available": False,
            "citation": "Not in current PDF extract",
            "shloka": "Not in current PDF extract",
            "clinical_focus": f"Not detailed separately in current corpus entry ({title}).",
        }

    return {
        "charaka": _map_legacy("charaka", "Charaka Samhita"),
        "sushruta": _map_legacy("sushruta", "Sushruta Samhita"),
        "madhava_nidana": _map_legacy("madhava", "Madhava Nidana"),
    }


def _find_matched_items(query_tokens: set[str], candidates: list[str]) -> list[str]:
    """Identify which canonical Lakshanas or Modern Markers directly overlap the patient query/labs."""
    meaningful_query = {t for t in query_tokens if len(t) >= 3 and t not in _STOPWORDS}
    if not meaningful_query:
        return []
    matched = []
    for item in candidates:
        item_tokens = {t for t in _tokenize(item) if len(t) >= 3 and t not in _STOPWORDS}
        if meaningful_query & item_tokens:
            matched.append(item)
    return matched


# ── Result dataclass (Diagnosis, Examination & Triage ONLY) ───────────────────

@dataclass
class VyadhiResult:
    id:                   str
    vyadhi_name:          str
    sanskrit_name:        str
    pratyatma_lakshana:   str
    pradhana_dosha:       str
    samhita:              str
    sthana:               str
    adhyaya:              str
    shloka_no:            str
    citation:             str
    shloka_text:          str
    samhita_perspectives: dict
    lakshanas:            list[str]
    subtypes_summary:     dict
    modern_markers:       list[str]
    examinations:         dict
    is_asadhya:           bool
    asadhya_note:         str
    emergency_red_flags:  list[str]
    matched_lakshanas:    list[str] = field(default_factory=list)
    matched_markers:      list[str] = field(default_factory=list)
    match_percentage:     float = 0.0
    vector_score:         float = 0.0
    bm25_score:           float = 0.0
    hybrid_score:         float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize ONLY diagnostic, examination, and red-flag triage fields (no Chikitsa/Pathya)."""
        return {
            "id":                   self.id,
            "vyadhi_name":          self.vyadhi_name,
            "sanskrit_name":        self.sanskrit_name,
            "pratyatma_lakshana":   self.pratyatma_lakshana,
            "pradhana_dosha":       self.pradhana_dosha,
            "samhita":              self.samhita,
            "sthana":               self.sthana,
            "adhyaya":              self.adhyaya,
            "shloka_no":            self.shloka_no,
            "citation":             self.citation,
            "shloka_text":          self.shloka_text,
            "samhita_perspectives": self.samhita_perspectives,
            "lakshanas":            self.lakshanas,
            "subtypes_summary":     self.subtypes_summary,
            "modern_markers":       self.modern_markers,
            "examinations":         self.examinations,
            "is_asadhya":           self.is_asadhya,
            "asadhya_note":         self.asadhya_note,
            "emergency_red_flags":  self.emergency_red_flags,
            "matched_lakshanas":    self.matched_lakshanas,
            "matched_markers":      self.matched_markers,
            "match_percentage":     self.match_percentage,
            "vector_score":         self.vector_score,
            "bm25_score":           self.bm25_score,
            "hybrid_score":         self.hybrid_score,
        }

    def __str__(self) -> str:
        asadhya_badge = " ⚠️ [ASADHYA / RED-FLAG WATCH]" if self.is_asadhya else ""
        return (
            f"━━━ {self.vyadhi_name} ({self.sanskrit_name}){asadhya_badge} ━━━\n"
            f"  Match Score : {self.match_percentage:.1f}% (vec={self.vector_score:.4f}, bm25={self.bm25_score:.4f})\n"
            f"  Pratyatma   : {self.pratyatma_lakshana}\n"
            f"  Citation    : {self.citation}\n"
            f"  Red Flags   : {len(self.emergency_red_flags)} flagged"
        )


# ── BM25 corpus builder ───────────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    """Tokenize Sanskrit, Hindi, and English terms cleanly."""
    return re.sub(r"[^\w\s]", " ", text.lower()).split()


def _build_bm25_corpus(payloads: list[dict]):
    """Build a BM25 index over lakshanas + modern_markers + subtypes + names + pratyatma."""
    from rank_bm25 import BM25Okapi

    tokenized_corpus = []
    for p in payloads:
        tokens: list[str] = []
        for lak in p.get("lakshanas", []):
            tokens.extend(_tokenize(lak))
        for mrk in p.get("modern_markers", []):
            tokens.extend(_tokenize(mrk))
        for rf in p.get("emergency_red_flags", []):
            tokens.extend(_tokenize(rf))
        subtypes = _parse_json_field(p.get("subtypes_summary"), {})
        if isinstance(subtypes, dict):
            for vals in subtypes.values():
                if isinstance(vals, list):
                    for v in vals:
                        tokens.extend(_tokenize(str(v)))
        tokens.extend(_tokenize(p.get("vyadhi_name", "")))
        tokens.extend(_tokenize(p.get("sanskrit_name", "")))
        tokens.extend(_tokenize(p.get("pratyatma_lakshana", "")))
        tokens.extend(_tokenize(p.get("pradhana_dosha", "")))
        tokenized_corpus.append(tokens)

    bm25 = BM25Okapi(tokenized_corpus)
    return bm25, tokenized_corpus


# ── Main engine ───────────────────────────────────────────────────────────────

class HybridSearchEngine:
    """
    Hybrid search: Qdrant semantic vector search + rank_bm25 keyword scoring
    with threshold verification and direct structured Samhita triage retrieval.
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

        from qdrant_client import QdrantClient

        qp = Path(qdrant_path)
        if not qp.is_absolute():
            if (Path.cwd() / qp).exists():
                qp = (Path.cwd() / qp).resolve()
            else:
                qp = (Path(__file__).parent / qp).resolve()
        else:
            qp = qp.resolve()

        log.info("Connecting to local Qdrant at: %s", qp)
        self.client = QdrantClient(path=str(qp))

        import torch
        torch.set_num_threads(1)

        from sentence_transformers import SentenceTransformer

        log.info("Loading embedding model: %s", embed_model)
        try:
            self.embed_model = SentenceTransformer(embed_model, local_files_only=True)
        except Exception:
            self.embed_model = SentenceTransformer(embed_model)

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

    def search(self, query: str, top_k: int = 5) -> list[VyadhiResult]:
        """
        Run hybrid search combining semantic similarity and keyword BM25 scoring.
        Returns ranked VyadhiResult objects populated strictly with Diagnostic,
        Samhita Perspective, Examination & Red-Flag Triage metadata.
        """
        if not self._payloads:
            return []

        query_vector = self.embed_model.encode(
            f"query: {query}", normalize_embeddings=True
        ).tolist()

        vec_hits = self._query_vector(query_vector=query_vector, limit=len(self._payloads))
        vec_scores: dict[int, float] = {
            hit.id: max(0.0, float(hit.score)) for hit in vec_hits
        }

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

        ranked = sorted(scored, key=lambda x: x["hybrid_score"], reverse=True)[:top_k]
        query_token_set = set(query_tokens)

        results: list[VyadhiResult] = []
        for item in ranked:
            pid = item["pid"]
            payload = next(
                (pt.payload for pt in vec_hits if pt.id == pid),
                self._payloads[self._ids.index(pid)] if pid in self._ids else {},
            )

            perspectives = normalize_samhita_perspectives(payload)
            subtypes_raw = _parse_json_field(payload.get("subtypes_summary"), {})
            exams_raw = _parse_json_field(
                payload.get("examinations"),
                {"ayurvedic_ashtasthana": [], "modern_physical": []},
            )
            lakshanas = payload.get("lakshanas", [])
            modern_markers = payload.get("modern_markers", [])

            matched_lak = _find_matched_items(query_token_set, lakshanas)
            matched_mrk = _find_matched_items(query_token_set, modern_markers)

            results.append(
                VyadhiResult(
                    id                   = payload.get("id", f"vyadhi_{pid:03d}"),
                    vyadhi_name          = payload.get("vyadhi_name", ""),
                    sanskrit_name        = payload.get("sanskrit_name", ""),
                    pratyatma_lakshana   = payload.get("pratyatma_lakshana", ""),
                    pradhana_dosha       = payload.get("pradhana_dosha", ""),
                    samhita              = payload.get("samhita", ""),
                    sthana               = payload.get("sthana", ""),
                    adhyaya              = payload.get("adhyaya", ""),
                    shloka_no            = payload.get("shloka_no", ""),
                    citation             = payload.get("citation", "") or perspectives["charaka"]["citation"],
                    shloka_text          = payload.get("shloka_text", "") or payload.get("pratyatma_lakshana", "") or perspectives["charaka"]["shloka"],
                    samhita_perspectives = perspectives,
                    lakshanas            = lakshanas,
                    subtypes_summary     = subtypes_raw if isinstance(subtypes_raw, dict) else {},
                    modern_markers       = modern_markers,
                    examinations         = exams_raw if isinstance(exams_raw, dict) else {"ayurvedic_ashtasthana": [], "modern_physical": []},
                    is_asadhya           = bool(payload.get("is_asadhya", False)),
                    asadhya_note         = payload.get("asadhya_note", ""),
                    emergency_red_flags  = payload.get("emergency_red_flags", []),
                    matched_lakshanas    = matched_lak if matched_lak else lakshanas[:4],
                    matched_markers      = matched_mrk,
                    match_percentage     = item["match_percentage"],
                    vector_score         = item["vector_score"],
                    bm25_score           = item["bm25_score"],
                    hybrid_score         = item["hybrid_score"],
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
        """
        thresh = threshold if threshold is not None else self.similarity_threshold
        results = self.search(query=query, top_k=top_k)

        if not results:
            return [], False, "Unverified / No exact Samhita match"

        top_match = results[0]
        if top_match.match_percentage < thresh:
            return results, False, "Unverified / No exact Samhita match"

        return results, True, "Verified Samhita Match"


# ── AyurParam Ollama Diagnostic Synthesis (3–4 Lines ONLY, Zero Chikitsa) ─────

AYURPARAM_SYSTEM_PROMPT = (
    "You are AyurParam, an Ayurvedic Diagnostic & Red-Flag Triage assistant for BAMS Vaidyas.\n"
    "STRICT RULES:\n"
    "- Write ONLY a concise 3-to-4 line clinical_summary explaining:\n"
    "  Line 1: Why the patient's Lakshanas and lab markers match the primary Vyadhi & Dosha-Dushya Samprapti.\n"
    "  Line 2: Subtype / clinical phenotype differentiation (e.g. Sthula vs Krisha, Sama vs Nirama, or mimic #2 differential).\n"
    "  Line 3: Priority bedside Ashtasthana/modern examination & emergency/rule-out watchpoint.\n"
    "- NEVER output herbs, formulations, Chikitsa, dosages, Pathya, or Apathya.\n"
    "- Be direct, clinical, and factual based only on the context provided."
)


def flatten_case_sheet_summary(
    case_sheet: dict[str, Any] | None = None,
    lab_markers_summary: str = "",
    max_words: int = 75,
) -> str:
    """
    Flatten ONLY filled/checked fields from the 8-step clinical case sheet
    into a concise clinical summary string (<100 words total when passed to AyurParam).
    """
    if not case_sheet:
        return ""

    parts: list[str] = []

    # Step 1: Demographics (omit Name for privacy/compactness; keep clinical descriptors)
    demo = case_sheet.get("demographics") or {}
    demo_bits: list[str] = []
    if demo.get("age") is not None:
        demo_bits.append(f"{demo['age']}y")
    if demo.get("sex"):
        demo_bits.append(str(demo["sex"]))
    if demo.get("ritu"):
        demo_bits.append(f"Ritu:{demo['ritu']}")
    if demo.get("location_desha"):
        demo_bits.append(f"Desha:{demo['location_desha']}")
    if demo.get("is_pregnant"):
        demo_bits.append("Pregnant")
    if demo.get("is_lactating"):
        demo_bits.append("Lactating")
    if demo_bits:
        parts.append("Demo:" + " ".join(demo_bits))

    # Step 2: Presenting Complaint + Duration
    pc = case_sheet.get("presenting_complaint") or {}
    if pc.get("complaint"):
        dur = f" ({pc['duration']})" if pc.get("duration") else ""
        parts.append(f"PC:{pc['complaint']}{dur}")

    # Step 3: HPC (SOCRATES — only non-empty)
    hpc = case_sheet.get("hpc_socrates") or {}
    hpc_bits: list[str] = []
    if hpc.get("site"):
        hpc_bits.append(f"Site:{hpc['site']}")
    if hpc.get("onset"):
        hpc_bits.append(f"Onset:{hpc['onset']}")
    if hpc.get("character"):
        chars = hpc["character"] if isinstance(hpc["character"], list) else [hpc["character"]]
        if chars:
            hpc_bits.append(f"Char:{','.join(chars)}")
    if hpc.get("radiation"):
        hpc_bits.append(f"Rad:{hpc['radiation']}")
    if hpc.get("associations"):
        hpc_bits.append(f"Assoc:{hpc['associations']}")
    if hpc.get("periodicity"):
        hpc_bits.append(f"Time:{hpc['periodicity']}")
    if hpc.get("severity") is not None:
        hpc_bits.append(f"Sev:{hpc['severity']}/10")
    if hpc_bits:
        parts.append("HPC:" + " ".join(hpc_bits))

    # Step 4: PMH
    pmh = case_sheet.get("pmh") or {}
    pmh_bits: list[str] = []
    if pmh.get("conditions"):
        pmh_bits.extend(pmh["conditions"])
    if pmh.get("surgeries"):
        pmh_bits.append(f"Surg:{pmh['surgeries']}")
    if pmh.get("infectious_history"):
        pmh_bits.append(f"Inf:{pmh['infectious_history']}")
    if pmh_bits:
        parts.append("PMH:" + ",".join(pmh_bits))

    # Step 5: Drug History & Allergies
    drugs = case_sheet.get("drug_allergy") or {}
    if drugs.get("current_medications"):
        parts.append(f"Meds:{drugs['current_medications']}")
    if drugs.get("allergies"):
        parts.append(f"Allergy:{drugs['allergies']}")

    # Step 6: Family History
    fhx = case_sheet.get("family_history") or {}
    fhx_bits = list(fhx.get("conditions") or [])
    if fhx.get("notes"):
        fhx_bits.append(fhx["notes"])
    if fhx_bits:
        parts.append("FHx:" + ",".join(fhx_bits))

    # Step 7: Social & Personal (non-empty)
    soc = case_sheet.get("social_personal") or {}
    soc_bits = [
        f"{k}:{v}"
        for k, v in soc.items()
        if isinstance(v, str) and v.strip()
    ]
    if soc_bits:
        parts.append("Soc:" + " ".join(soc_bits[:3]))

    # Step 8: ROS (only checked items)
    ros = case_sheet.get("ros") or {}
    ros_items: list[str] = []
    for sys_items in ros.values():
        if isinstance(sys_items, list):
            ros_items.extend(sys_items)
    if ros_items:
        parts.append("ROS:" + ",".join(ros_items))

    # Lab biomarkers
    if lab_markers_summary and "No specific" not in lab_markers_summary:
        parts.append(f"Labs:{lab_markers_summary}")

    flattened = " | ".join(parts)
    words = flattened.split()
    if len(words) > max_words:
        flattened = " ".join(words[:max_words])
    return flattened


def synthesize_clinical_insights(
    patient_context: dict[str, Any],
    top_vyadhis: list[VyadhiResult],
    lab_markers_summary: str = "",
    safety_summary: str = "",
    model_name: str = OLLAMA_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    timeout: float = 500.0,
) -> dict[str, Any]:
    """
    Generate a concise 3-to-4 line diagnostic & triage clinical_summary using Ollama (AyurParam 2.9B).
    Flattens only filled fields (<100 words total) before passing to Ollama.
    Strict Ollama options: temperature=0.15, repeat_penalty=1.15, num_predict=220.
    Falls back to deterministic classical diagnostic rationale if Ollama is unreachable.
    """
    if not top_vyadhis:
        msg = "No verified Samhita Vyadhi match met the threshold. Perform broad Rogi-Roga Pariksha and baseline lab screening before narrowing the differential."
        return {
            "status": "unverified",
            "model": model_name,
            "clinical_summary": msg,
            "flattened_prompt": "",
            "is_fallback": True,
        }

    top = top_vyadhis[0]
    second = top_vyadhis[1] if len(top_vyadhis) > 1 else None

    flattened_case = patient_context.get("flattened_summary") or flatten_case_sheet_summary(
        patient_context.get("case_sheet"),
        lab_markers_summary=lab_markers_summary,
        max_words=68,
    )
    if not flattened_case:
        # Legacy flat fallback
        flattened_case = " ".join(
            f"{patient_context.get('age', 'N/A')}y {patient_context.get('gender', '')} "
            f"Ritu:{patient_context.get('ritu', '')} Sx:{patient_context.get('lakshanas', '')} "
            f"Labs:{lab_markers_summary}".split()[:68]
        )

    # Strictly keep total prompt < 100 words for fast, hallucination-free AyurParam 2.9B inference
    raw_prompt = (
        f"{flattened_case}\n"
        f"Match1:{top.vyadhi_name.split('(')[0].strip()}({top.match_percentage:.0f}%)"
        + (f" Match2:{second.vyadhi_name.split('(')[0].strip()}({second.match_percentage:.0f}%)" if second else "")
        + (f" Guard:{safety_summary}" if safety_summary else "")
        + " 3-4 line diagnosis/triage only:"
    )
    prompt_words = raw_prompt.split()
    context_prompt = " ".join(prompt_words[:95]) if len(prompt_words) > 95 else raw_prompt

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
        print("Paylaod", payload)
        httpx_timeout = httpx.Timeout(connect=1.5, read=timeout, write=5.0, pool=2.0)
        with httpx.Client(timeout=httpx_timeout) as client:
            resp = client.post(url, json=payload)
            if resp.status_code == 200:
                data = resp.json()
                print("response ayurparam: ",data)
                summary = data.get("response", "").strip()
                if summary:
                    return {
                        "status": "success",
                        "model": model_name,
                        "clinical_summary": summary,
                        "flattened_prompt": context_prompt,
                        "is_fallback": False,
                    }
            else:
                log.warning("Ollama API returned HTTP %d: %s", resp.status_code, resp.text)
    except Exception as exc:
        log.info("Ollama unavailable/timed out (%s). Using deterministic diagnostic synthesis.", exc)

    # ── Deterministic 3–4 Line Diagnostic, Examination & Triage Synthesis ───────
    v_lower = top.vyadhi_name.lower()
    age_val = float(patient_context.get("age", 35) or 35)
    is_preg = bool(patient_context.get("is_pregnant", False))
    diff_note = f" vs. {second.vyadhi_name.split('(')[0].strip()} ({second.match_percentage:.1f}%)" if second else ""

    if "prameha" in v_lower or "madhumeha" in v_lower:
        phenotype = (
            "Young/lean Krisha Pramehi (Vataja / potential Type 1 DM or LADA)"
            if (age_val < 30 or any(w in patient_context.get("lakshanas", "").lower() for w in ["krisha", "lean", "weight loss"]))
            else "Kapha-Meda dominant Sthula Pramehi vs. Pittaja-Vataja subtype"
        )
        preg_note = " In pregnancy, prioritize 75g OGTT/DIPSI to distinguish GDM from benign renal glycosuria." if is_preg else ""
        fallback_summary = (
            f"Primary alignment is with Prameha / Madhumeha ({top.match_percentage:.1f}%), driven by Bahudrava Shleshma & 10 Dushyas manifesting as Prabhuta Avila Mutrata{diff_note}.\n"
            f"Phenotype & Subtype Triage: Classify clinically into {phenotype}; evaluate 20 classical urinary subtypes via urinalysis, HbA1c, and Fasting C-Peptide.{preg_note}\n"
            f"Priority Examination & Red-Flag Screen: Perform Mutra/Taila Bindu Pariksha, monofilament neuropathy check, dilated fundoscopy, and immediately screen blood/urine ketones & pH if Glucose >250 mg/dL (DKA/HHS rule-out)."
        )
    elif "amavata" in v_lower:
        fallback_summary = (
            f"Symptom cluster strongly matches Amavata ({top.match_percentage:.1f}%), reflecting Ama-obstructed Vata (Srotovibandha) localizing to Sandhis with systemic Agnimandya{diff_note}.\n"
            f"Differential Trap: Prolonged morning stiffness (>60 min), symmetrical swelling, and elevated CRP/ESR distinguish systemic Amavata from localized degenerative Sandhivata (crepitus without fever/Ama).\n"
            f"Priority Examination & Red-Flag Screen: Confirm coated Jihva (Samalepa), DAS28 symmetrical small-joint tenderness, RF/Anti-CCP (+ANA in females), and immediately rule out cardiac Hridgraha (chest pain/pericardial rub) or monoarticular septic joint."
        )
    elif "visarpa" in v_lower:
        fallback_summary = (
            f"Clinical presentation aligns with Visarpa ({top.match_percentage:.1f}%), driven by rapid centrifugal Pitta-Rakta-Twak-Mamsa spread (Drutagati & Agnidagdha blistering){diff_note}.\n"
            f"Subtype & Prognosis Differentiation: Separate localized Erysipelas / dermatomal Herpes Zoster from life-threatening Abhyantara, Agneya (live-coal burn), and Kardama (necrotic sloughing) Visarpa.\n"
            f"CRITICAL Bedside & Red-Flag Triage: Demarcate erythema border with a pen to track spread rate; urgently screen vital signs for sepsis/shock, crepitus (necrotizing fasciitis), and Hutchinson's sign if facial."
        )
    elif "pandu" in v_lower:
        fallback_summary = (
            f"Findings match Pandu Roga ({top.match_percentage:.1f}%), characterized by Pitta-dominant Dhatu-shaithilya causing Rasa-Rakta depletion, Varna-Bala loss, and Pindikodveshtana{diff_note}.\n"
            f"Differential & Etiology Stratification: Categorize microcytic/Mridbhakshanajanya (iron/pica) vs. Pittaja hemolytic jaundice transition (Kamala) vs. nutritional B12 deficiency via MCV, Ferritin, and Bilirubin.\n"
            f"Priority Examination & Red-Flag Screen: Inspect conjunctiva/nailbeds, calf tenderness, scleral icterus, and triage urgently if Hb <7.0 g/dL, dyspnea at rest, or pancytopenia signs appear."
        )
    elif "amlapitta" in v_lower:
        fallback_summary = (
            f"Symptom profile matches Amlapitta ({top.match_percentage:.1f}%), driven by Vidagdha Pitta increasing Amla-Drava gunas in Amashaya and producing Hrit-Kantha Daha & Tikta-Amlodgara{diff_note}.\n"
            f"Differential Stratification: Distinguish Urdhwaga (reflux/vomiting) from Adhoga (burning loose stools) and rule out structural abdominal Gulma (palpable mass) via soft epigastric palpation.\n"
            f"CRITICAL Bedside Rule-Out: Never label retrosternal chest burning benign Amlapitta until Acute Coronary Syndrome (ECG + Troponin) and GI bleed alarms (melena/hematemesis/dysphagia) are excluded."
        )
    elif "raktapitta" in v_lower:
        fallback_summary = (
            f"Spontaneous non-traumatic bleeding matches Raktapitta ({top.match_percentage:.1f}%), where aggravated Ushna-Tikshna Pitta liquefies and forces Rakta through upper or lower channels{diff_note}.\n"
            f"Prognostic Tract Stratification: Separate single-tract Urdhwaga (Sadhya) and Adhoga (Yapya) from simultaneous Ubhayaga or cutaneous Tiryag bleeding (Asadhya thrombocytopenia/coagulopathy).\n"
            f"CRITICAL Emergency & Lab Triage: Immediately verify postural BP/HR shock vitals, order STAT CBC (Platelets <50k), PT/INR, and rule out airway-threatening hemoptysis or hematemesis."
        )
    elif "gulma" in v_lower:
        fallback_summary = (
            f"Localized abdominal mass and colicky distension align with Gulma ({top.match_percentage:.1f}%), centered on Vata obstruction across the 5 classical abdominal sites{diff_note}.\n"
            f"Differential & Subtype Focus: Distinguish shifting spastic Vataja masses from fixed stony-hard Ashmopama Sannipataja lumps (GI malignancy mimic) and female-specific Rakta Gulma.\n"
            f"MANDATORY Rule-Out & Bedside Exam: In reproductive-age females, obtain STAT Beta-hCG & Pelvic USG BEFORE deep palpation to rule out Pregnancy / Ectopic gestation; screen acute abdomen or pulsatile AAA."
        )
    elif "rajayakshma" in v_lower:
        fallback_summary = (
            f"Progressive wasting, scapular distress, and chronic pulmonary signs align with Rajayakshma ({top.match_percentage:.1f}%), marked by progressive Dhatukshaya and Ekadasha Rupa progression{diff_note}.\n"
            f"Syndrome & Prognosis Staging: Stratify Trirupa vs. Shadrupa vs. Asadhya Ekadasha Rupa; correlate post-tussive apical crackles and BMI (<16) with Sputum AFB / CBNAAT and Chest X-Ray.\n"
            f"CRITICAL Emergency & Isolation Triage: Hemoptysis (Raktashthivana), AFB positivity, or refractory diarrhea mandates immediate respiratory isolation and urgent hospital/ATT evaluation."
        )
    elif "jwara" in v_lower:
        fallback_summary = (
            f"Presentation aligns with {top.vyadhi_name.split('(')[0].strip()} ({top.match_percentage:.1f}%), characterized by Dosha-Rasa admixture expelling Jatharagni to the exterior and causing Santapa & Swedavrodha{diff_note}.\n"
            f"Stage & Periodicity Classification: Determine acute Ama (days 1-6, anhidrosis, heaviness) vs. Pachyamana vs. Nirama (~day 8) status, or chart cyclic Vishama periodicity (Santata/Tritiyaka/Chaturthaka).\n"
            f"Priority Examination & Red-Flag Screen: Assess tongue coating (Paridagdha Khara Jihwa in Sannipata), splenomegaly, smear/RDT/Widal/Dengue NS1, and escalate urgently for sepsis, meningitis, or Karnamula parotitis."
        )
    else:
        matched_str = ", ".join(top.matched_lakshanas[:3]) if top.matched_lakshanas else ", ".join(top.lakshanas[:3])
        fallback_summary = (
            f"Patient profile aligns with {top.vyadhi_name} ({top.match_percentage:.1f}%) based on matched Lakshanas ({matched_str}) and Dosha context ({top.pradhana_dosha or top.citation}){diff_note}.\n"
            f"Differential & Diagnostic Focus: Cross-verify subtypes and confirm etiology using the recommended biomarker panel ({', '.join(top.modern_markers[:3])}).\n"
            f"Priority Bedside Examination & Triage: Complete targeted Ashtasthana and systemic physical examinations above, and screen all listed emergency red flags prior to final clinical staging."
        )

    return {
        "status": "fallback_deterministic",
        "model": "authoritative_diagnostic_synthesis",
        "clinical_summary": fallback_summary,
        "flattened_prompt": context_prompt,
        "is_fallback": True,
    }
