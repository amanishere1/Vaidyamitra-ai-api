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
  5. Local Ollama AyurParam (2.9B) concise 3-sentence Diagnostic/Triage clinical_summary
     with options: {"temperature": 0.1, "top_p": 0.85, "repeat_penalty": 1.15, "num_predict": 150, "num_ctx": 2048}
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
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "62.0"))
OLLAMA_BASE_URL      = os.getenv("OLLAMA_BASE_URL",     "http://localhost:11434")
OLLAMA_MODEL         = os.getenv("OLLAMA_MODEL",        "hf.co/A-Aryam/AyurParam-GGUF:Q4_K_M")

log = logging.getLogger("rag_engine")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

_STOPWORDS = {
    "with", "and", "the", "for", "from", "into", "over", "under", "high", "low",
    "elevated", "marked", "severe", "pain", "chronic", "acute", "disease", "disorder",
    "mild", "moderate", "normal", "abnormal", "blood", "urine", "test", "level",
    "day", "days", "week", "weeks", "month", "months", "year", "years", "hour", "hours",
    "gradual", "sudden", "subacute", "progressive", "insidious", "episodic", "intermittent",
    "recurrent", "episodes", "duration", "onset", "site", "character",
    "right", "left", "bilateral", "unilateral", "sided", "upper", "lower", "throbbing",
    "light", "sensitivity", "visual", "aura",
    "और", "में", "मैं", "भी", "है", "हैं", "का", "की", "के", "से", "को", "पर",
}

_DURATION_STOPWORDS = {
    "day", "days", "week", "weeks", "month", "months", "year", "years", "hour", "hours",
    "gradual", "sudden", "subacute", "progressive", "insidious", "episodic", "intermittent",
    "recurrent", "episodes", "duration", "onset", "site", "character",
    "right", "left", "bilateral", "unilateral", "sided", "upper", "lower", "throbbing",
    "severe", "mild", "moderate", "light", "sensitivity", "visual", "aura",
    "and", "with", "the", "for", "from", "और", "में", "मैं", "भी", "है", "हैं", "का", "की", "के", "से", "को", "पर",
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
    has_exact_evidence:   bool = False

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
    """Tokenize Sanskrit, Hindi (preserving Devanagari matras), and English terms cleanly."""
    raw = re.sub(r"[^\w\s\u0900-\u097F]", " ", text.lower()).split()
    return [t for t in raw if len(t) >= 2 and not t.isdigit() and t not in _DURATION_STOPWORDS]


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

        max_bm25 = max(raw_bm25_scores) if raw_bm25_scores else 0.0
        # Enforce an absolute BM25 floor so single trivial token hits never inflate b_norm to 1.0
        bm25_denom = max(max_bm25, 13.0)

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
            v_norm  = max(0.0, min(1.0, (v_score - 0.74) / 0.16))
            b_norm  = min(1.0, b_score / bm25_denom) if bm25_denom > 0 else 0.0

            combined_score = (w_vec * v_norm) + (w_bm25 * b_norm)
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
            matched_name = _find_matched_items(
                query_token_set,
                [
                    payload.get("vyadhi_name", ""),
                    payload.get("sanskrit_name", ""),
                    payload.get("pratyatma_lakshana", ""),
                ],
            )
            has_evidence = bool(matched_lak or matched_mrk or matched_name)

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
                    has_exact_evidence   = has_evidence,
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
        Search and evaluate whether the top match meets both the calibrated threshold
        and direct Samhita symptom/biomarker domain overlap. Otherwise triggers Exploratory Mode.
        """
        thresh = threshold if threshold is not None else self.similarity_threshold
        results = self.search(query=query, top_k=top_k)

        if not results:
            return [], False, "Exploratory AyurParam Mode (No Samhita corpus match)"

        top_match = results[0]
        has_corpus_signal = top_match.has_exact_evidence or top_match.bm25_score >= 8.0
        if top_match.match_percentage < thresh or not has_corpus_signal:
            return results, False, "Exploratory AyurParam Mode (No verified Samhita corpus match)"

        return results, True, "Verified Samhita Match"


# ── AyurParam Ollama Diagnostic Synthesis (3–4 Lines ONLY, Zero Chikitsa) ─────

AYURPARAM_SYSTEM_PROMPT = (
    "You are AyurParam, a Zero-Chikitsa Ayurvedic Clinical Triage Synthesizer. "
    "Output ONLY valid JSON matching the schema with 1 crisp sentence per field (max 24 words each). "
    "Do NOT recap patient demographics, invent unstated numbers/titers, call Amavata a subtype of Vatarakta, "
    "or suggest medicines, herbs, analgesics, fluids, therapies, or diet."
)

AYURPARAM_EXPLORATORY_SYSTEM_PROMPT = (
    "You are AyurParam in Exploratory Diagnostic Mode (outside the 15-Vyadhi corpus). "
    "Output ONLY valid JSON matching the schema with 1 crisp sentence per field (max 24 words each). "
    "Give provisional Ayurvedic Dosha-Srotas + modern differentials, lab/red-flag traps, and next bedside Pariksha. "
    "Do NOT invent Shloka numbers or suggest medicines, herbs, oils, Panchakarma, analgesics, fluids, or diet."
)

SYNTHESIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "diagnosis": {
            "type": "string",
            "description": "1 crisp sentence (max 24 words): primary Vyadhi or provisional Dosha-Srotas diagnosis and seasonal correlation. No demographic recap.",
        },
        "lab_differential": {
            "type": "string",
            "description": "1 crisp sentence (max 24 words): correlate abnormal labs or symptoms with differential rule-outs.",
        },
        "bedside_exam_priority": {
            "type": "string",
            "description": "1 crisp sentence (max 24 words): ONLY bedside physical exams and Ashtasthana Pariksha checks to perform next. Never suggest therapies, oils, herbs, drugs, or diet.",
        },
    },
    "required": ["diagnosis", "lab_differential", "bedside_exam_priority"],
}

_FEW_SHOT_VERIFIED_USER = (
    "Top Match: Prameha (92%) | Key Symptoms: excessive turbid urination, thirst, burning soles | "
    "Season: Sharad | Abnormal Labs: HbA1c 8.6%, FBS 194 mg/dL | "
    "Secondary: Pittaja Prameha, Mutrakrichra | Mandatory Rule-Outs: DKA, Neuropathy"
)

_FEW_SHOT_VERIFIED_ASSISTANT = json.dumps({
    "diagnosis": "Excessive turbid urination and burning soles in Sharad Ritu point strongly toward Kapha-Pitta Prameha.",
    "lab_differential": "Elevated HbA1c (8.6%) and FBS (194 mg/dL) confirm overt progression; exclude Mutrakrichra if dysuria coexists.",
    "bedside_exam_priority": "Immediately check urine ketones, Nadi Pariksha, and monofilament foot sensation to rule out DKA and neuropathy.",
})

_FEW_SHOT_EXPLORATORY_USER = (
    "Symptoms: chronic indigestion, epigastric bloating, sour taste after meals | Season: Varsha | "
    "Abnormal Labs: None | Mandatory Rule-Outs: Peptic ulcer screen"
)

_FEW_SHOT_EXPLORATORY_ASSISTANT = json.dumps({
    "diagnosis": "Post-prandial epigastric bloating and sour taste in Varsha Ritu suggest Vata-Pitta Agnimandya along Annavaha Srotas.",
    "lab_differential": "Exclude structural peptic ulceration, hepatobiliary disease, and H. pylori gastritis via targeted baseline labs and imaging.",
    "bedside_exam_priority": "Perform abdominal palpation, Jihva Pariksha, and Nadi Pariksha while screening alarm signs before diagnosis.",
})

_EXPLORATORY_FAKE_CITATION_RE = re.compile(
    r"॥|"
    r"\b(?:Ca|Ch|Su|Ma|A\.?H\.?)\s*\.\s*(?:Chi|Ni|Su|Ut|Ka|Sh|Si)\s*\.\s*\d+|"
    r"\b(?:Charaka|Sushruta|Madhava\s+Nidana|Ashtanga\s+Hridaya)\s+(?:Samhita\s*,?\s*)?"
    r"(?:Chikitsa|Nidana|Sutra|Uttara|Sharira|Kalpa)?\s*(?:Sthana|Tantra|Adhyaya)?\s*\d+|"
    r"\b(?:Adhyaya|Shloka|Verse)\s+\d+",
    re.IGNORECASE,
)

_HALLUCINATION_PHRASES = (
    "in this video",
    "in this case study",
    "youtube",
    "subscribe",
    "hello everyone",
    "hi guys",
    "welcome back",
    "thanks for watching",
    "in this episode",
    "ritukshaya",
    "hemanta desha",
    "based on the given information",
    "based on the provided information",
    "here are some key points",
    "support this connection",
    "subtype of vatarakta",
)

_CHIKITSA_LEAK_RE = re.compile(
    r"\b(?:"
    r"guggulu|kwath|kashaya|churna|vati|gutika|ghrita|asava|arishta|bhasma|rasayana|"
    r"panchakarma|virechana|vamana|basti|nasya|raktamokshana|langhana|swedana|snehana|lepa|"
    r"shirodhara|shamaka|shamana|ama\s+pachana|pathya|apathya|ahara|vihara|"
    r"ashwagandha|guduchi|shunthi|triphala|gokshura|punarnava|eranda|chandana|shankhapushpi|jatamansi|"
    r"simhanada|yogaraja|dashamoola|giloy|ginger|herbal\s+tea|methotrexate|hydroxychloroquine|prednisolone|"
    r"metformin|insulin|paracetamol|acetaminophen|aspirin|ibuprofen|analgesics?|painkillers?|prescribe|dosage|"
    r"iv\s+fluids?|administer(?:ing)?|"
    r"mg\s+(?:daily|twice|thrice|od|bd|tds)|"
    r"start\s+(?:therapy|medication|nsaid|steroid|antibiotic)|"
    r"take\s+[^\n.]{0,25}\btablets?|"
    r"avoid\s+(?:curd|yogurt|dairy|heavy meals|cold water|ushna)"
    r")\b|\btaila\b(?!\s*bindu)",
    re.IGNORECASE,
)


def _truncate_words(text: str, max_words: int) -> str:
    words = (text or "").split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + "..."


def _clean_ritu_label(ritu: str) -> str:
    raw = (ritu or "").strip()
    if not raw or raw.lower() == "not specified":
        return ""
    # Convert "Hemanta (हेमन्त • Early Winter)" -> "Hemanta (Early Winter)"
    cleaned = re.sub(r"\([^)]*[•·]\s*([^)]+)\)", r"(\1)", raw)
    return re.sub(r"\s+", " ", cleaned).strip()


def _compact_lab_summary(abnormal_labs: str, max_items: int = 5) -> str:
    """Compact abnormal biomarker strings cleanly at marker boundaries without clipping values."""
    if not abnormal_labs:
        return ""
    items: list[str] = []
    for raw_item in abnormal_labs.split(";"):
        item = re.sub(r"\s*\([^)]+\)(?=\s*:)", "", raw_item).strip()
        if item:
            items.append(item)
        if len(items) >= max_items:
            break
    return "; ".join(items)


def validate_ayurparam_response(
    response_text: str,
    patient_name: str = "",
    done_reason: str = "",
    exploratory: bool = False,
) -> tuple[bool, str]:
    """Reject empty, truncated, verbose, off-script, fake-cited, or Chikitsa-leaking LLM responses."""
    cleaned = (response_text or "").strip()
    words = cleaned.split()
    if len(cleaned) < 25 or len(words) < 8:
        return False, "empty_or_too_short"

    if done_reason == "length" or not cleaned.endswith((".", "!", "?", "।", "॥")):
        return False, "truncated_incomplete_sentence"

    paragraphs = [line.strip() for line in cleaned.splitlines() if line.strip()]
    max_words = 175 if exploratory else 165
    if len(paragraphs) > 4 or len(words) > max_words:
        return False, "exceeds_concise_limit"

    lower = cleaned.lower()
    for phrase in _HALLUCINATION_PHRASES:
        if phrase in lower:
            return False, f"hallucination_phrase:{phrase}"

    if "ritu" not in (patient_name or "").strip().lower():
        season_prefixes = ("hemanta", "shishira", "vasanta", "grishma", "varsha", "sharad", "ayurvedic", "current")
        for match in re.finditer(r"\britu\b", cleaned, re.IGNORECASE):
            before = cleaned[max(0, match.start() - 25):match.start()].lower().strip(" ,.;:(")
            after = cleaned[match.end():match.end() + 28].lower()
            has_season_context = any(before.endswith(sp) for sp in season_prefixes) or after.strip().startswith("season")
            personified = (
                after.startswith(("'s", ","))
                or bool(re.match(r"\s+(?:is\s+a|has|presents|experiences|complains|reports|suffers|shows|was)\b", after))
                or any(before.endswith(p) for p in ("patient", "named", "mrs", "mrs.", "ms", "ms."))
            )
            if personified and not has_season_context:
                return False, "confused_ritu_with_patient"

    if exploratory and _EXPLORATORY_FAKE_CITATION_RE.search(cleaned):
        return False, "exploratory_ungrounded_citation"

    if _CHIKITSA_LEAK_RE.search(cleaned):
        return False, "chikitsa_leakage"

    return True, "ok"


def build_exploratory_ayurparam_prompt(
    patient_context: dict[str, Any],
    lab_markers_summary: str = "",
    safety_summary: str = "",
) -> str:
    """
    Build concise clinical-signal-only exploratory prompt (<100 words).
    Omits patient Name/Age intentionally so 2.9B does not recap demographics or flip gender/name.
    """
    case_sheet = patient_context.get("case_sheet") or {}
    demo = case_sheet.get("demographics") or {}
    pc = case_sheet.get("presenting_complaint") or {}
    hpc = case_sheet.get("hpc_socrates") or {}

    parts: list[str] = []
    complaint = (
        patient_context.get("chief_complaint")
        or pc.get("complaint")
        or patient_context.get("lakshanas")
        or ""
    ).strip()
    if hpc.get("site"):
        complaint = f"{complaint}; {hpc['site']}".strip("; ")
    if complaint:
        parts.append(f"Symptoms: {_truncate_words(complaint, 22)}")

    ritu_clean = _clean_ritu_label(str(patient_context.get("ritu") or demo.get("ritu") or ""))
    if ritu_clean:
        parts.append(f"Season: {ritu_clean}")

    abnormal_labs = (patient_context.get("abnormal_labs") or "").strip()
    if not abnormal_labs and lab_markers_summary and "No specific" not in lab_markers_summary:
        abnormal_labs = lab_markers_summary.strip()
    parts.append(f"Abnormal Labs: {_compact_lab_summary(abnormal_labs, max_items=5) or 'None'}")

    safety_highlights = patient_context.get("safety_highlights") or []
    red_flags = "; ".join(str(s).strip() for s in safety_highlights[:3] if str(s).strip()) or safety_summary.strip()
    parts.append(f"Mandatory Rule-Outs: {_truncate_words(red_flags, 16) or 'Standard neurological and systemic red-flag screen'}")

    prompt_text = " | ".join(parts)
    words = prompt_text.split()
    return " ".join(words[:95]) if len(words) > 95 else prompt_text


def _build_exploratory_deterministic_synthesis(
    patient_context: dict[str, Any],
    safety_summary: str = "",
) -> str:
    """Grounded, non-hallucinating 3-line exploratory synthesis when Ollama is unreachable/rejected."""
    case_sheet = patient_context.get("case_sheet") or {}
    demo = case_sheet.get("demographics") or {}
    pc = case_sheet.get("presenting_complaint") or {}
    ros = case_sheet.get("ros") or {}

    name = (patient_context.get("name") or demo.get("name") or "").strip()
    age_raw = patient_context.get("age") if patient_context.get("age") is not None else demo.get("age")
    sex = (patient_context.get("gender") or demo.get("sex") or "").strip()
    age_str = (
        str(int(float(age_raw)))
        if age_raw is not None and float(age_raw).is_integer()
        else (str(age_raw) if age_raw is not None else "")
    )
    patient_ref = (
        f"{name} ({age_str}y {sex})".strip()
        if (name and name.lower() != "anonymous" and (age_str or sex))
        else (name or f"this {age_str}y {sex} patient".strip())
    )
    ritu_clean = _clean_ritu_label(str(patient_context.get("ritu") or demo.get("ritu") or ""))
    ritu_phrase = f" during {ritu_clean}" if ritu_clean else ""
    complaint = _truncate_words(
        (patient_context.get("chief_complaint") or pc.get("complaint") or patient_context.get("lakshanas") or "").strip(),
        18,
    )

    ros_active = [
        sys_name.upper()
        for sys_name, vals in ros.items()
        if isinstance(vals, list) and vals
    ]
    ros_note = f" across {', '.join(ros_active)} systems" if ros_active else ""

    abnormal_labs = _compact_lab_summary((patient_context.get("abnormal_labs") or "").strip(), max_items=4)
    lab_line = (
        f"Abnormal findings ({abnormal_labs}) require targeted etiologic correlation alongside active rule-out guards ({_truncate_words(safety_summary, 14) or 'acute red-flag screening'})."
        if abnormal_labs
        else (
            f"Active safety guardrails ({_truncate_words(safety_summary, 14)}) must be cleared urgently before settling on a non-urgent functional impression."
            if safety_summary
            else "Obtain baseline CBC, ESR/CRP, metabolic panel, and system-specific imaging since no verified 15-Vyadhi corpus entry matched cleanly."
        )
    )

    return (
        f"In {patient_ref}{ritu_phrase}, presenting symptoms ({complaint or 'unclassified pattern'}{ros_note}) fall outside the verified 15-Vyadhi corpus and require direct Srotas-level Dosha–Dushya differential diagnosis rather than forced corpus labeling.\n"
        f"{lab_line}\n"
        f"Prioritize targeted modern physical + neurological/regional examination alongside Ashtasthana Pariksha (Nadi, Jihva, Mala, Mutra, Sparsha) before finalizing diagnosis."
    )


def build_ayurparam_prompt(
    patient_context: dict[str, Any],
    top_vyadhis: list[VyadhiResult],
    lab_markers_summary: str = "",
    safety_summary: str = "",
) -> str:
    """
    Build clean diagnostic-signal prompt (<100 words) for AyurParam /api/chat JSON schema.
    Demographics (Name/Age/Sex) are omitted from the LLM prompt and attached in Python after synthesis
    so the 2.9B model never paraphrases or hallucinates patient identity.
    """
    case_sheet = patient_context.get("case_sheet") or {}
    demo = case_sheet.get("demographics") or {}
    pc = case_sheet.get("presenting_complaint") or {}

    parts: list[str] = []
    if top_vyadhis:
        top = top_vyadhis[0]
        top_name = top.vyadhi_name.split("(")[0].split("—")[0].strip()
        raw_dosha = re.sub(r"[\u0900-\u097F]+", " ", (getattr(top, "pradhana_dosha", "") or "").split("(")[0])
        dosha_hint = re.sub(r"^[\s+/•,-]+|[\s+/•,-]+$", "", re.sub(r"\s+", " ", raw_dosha))
        if len(re.findall(r"[A-Za-z]+", dosha_hint)) >= 1:
            parts.append(f"Top Match: {top_name} ({top.match_percentage:.0f}%, {dosha_hint})")
        else:
            parts.append(f"Top Match: {top_name} ({top.match_percentage:.0f}%)")

    complaint = (
        patient_context.get("chief_complaint")
        or pc.get("complaint")
        or patient_context.get("lakshanas")
        or ""
    ).strip()
    if complaint:
        parts.append(f"Key Symptoms: {_truncate_words(complaint, 18)}")

    ritu_clean = _clean_ritu_label(str(patient_context.get("ritu") or demo.get("ritu") or ""))
    if ritu_clean:
        parts.append(f"Season: {ritu_clean}")

    abnormal_labs = (patient_context.get("abnormal_labs") or "").strip()
    if not abnormal_labs and lab_markers_summary and "No specific" not in lab_markers_summary:
        abnormal_labs = lab_markers_summary.strip()
    if abnormal_labs:
        parts.append(f"Abnormal Labs: {_compact_lab_summary(abnormal_labs, max_items=5)}")

    if len(top_vyadhis) > 1:
        others = ", ".join(
            f"{v.vyadhi_name.split('(')[0].split('—')[0].split('&')[0].strip()} ({v.match_percentage:.0f}%)"
            for v in top_vyadhis[1:3]
        )
        parts.append(f"Secondary: {others}")

    safety_highlights = patient_context.get("safety_highlights") or []
    red_flags = "; ".join(str(s).strip() for s in safety_highlights[:3] if str(s).strip()) or safety_summary.strip()
    if red_flags:
        parts.append(f"Mandatory Rule-Outs: {_truncate_words(red_flags, 14)}")

    prompt_text = " | ".join(parts)
    words = prompt_text.split()
    if len(words) > 95:
        prompt_text = " ".join(words[:95])
    return prompt_text


def flatten_case_sheet_summary(
    case_sheet: dict[str, Any] | None = None,
    lab_markers_summary: str = "",
    max_words: int = 75,
) -> str:
    """
    Flatten ONLY filled/checked fields from the 8-step clinical case sheet
    into clean natural-language clinical prose (<100 words total).
    """
    if not case_sheet:
        return ""

    parts: list[str] = []

    demo = case_sheet.get("demographics") or {}
    name = (demo.get("name") or "").strip() or "Unidentified patient"
    age = demo.get("age")
    sex = (demo.get("sex") or "").strip()
    age_str = str(int(age)) if isinstance(age, (int, float)) and float(age).is_integer() else (str(age) if age is not None else "")
    demo_desc = ", ".join(bit for bit in [name, f"{age_str}-year-old {sex}".strip() if (age_str or sex) else ""] if bit)
    if demo.get("is_pregnant"):
        demo_desc += " (Pregnant)"
    if demo.get("is_lactating"):
        demo_desc += " (Lactating)"
    if demo_desc:
        parts.append(f"Patient: {demo_desc}")

    ritu_clean = _clean_ritu_label(str(demo.get("ritu") or ""))
    if ritu_clean:
        parts.append(f"Current Season (Ayurvedic Ritu): {ritu_clean}")
    if demo.get("location_desha"):
        parts.append(f"Region (Desha): {demo['location_desha']}")

    pc = case_sheet.get("presenting_complaint") or {}
    if pc.get("complaint"):
        dur = f" ({pc['duration']})" if pc.get("duration") else ""
        parts.append(f"Chief Complaint: {pc['complaint']}{dur}")

    hpc = case_sheet.get("hpc_socrates") or {}
    hpc_bits: list[str] = []
    if hpc.get("site"):
        hpc_bits.append(f"site {hpc['site']}")
    if hpc.get("onset"):
        hpc_bits.append(f"onset {hpc['onset']}")
    if hpc.get("character"):
        chars = hpc["character"] if isinstance(hpc["character"], list) else [hpc["character"]]
        if chars:
            hpc_bits.append(", ".join(chars))
    if hpc.get("associations"):
        hpc_bits.append(f"with {hpc['associations']}")
    if hpc.get("periodicity"):
        hpc_bits.append(f"timing {hpc['periodicity']}")
    if hpc.get("severity") is not None:
        hpc_bits.append(f"severity {hpc['severity']}/10")
    if hpc_bits:
        parts.append("HPC: " + "; ".join(hpc_bits))

    pmh = case_sheet.get("pmh") or {}
    pmh_bits = list(pmh.get("conditions") or [])
    if pmh.get("surgeries"):
        pmh_bits.append(pmh["surgeries"])
    if pmh.get("infectious_history"):
        pmh_bits.append(pmh["infectious_history"])
    if pmh_bits:
        parts.append("PMH: " + ", ".join(pmh_bits))

    drugs = case_sheet.get("drug_allergy") or {}
    if drugs.get("current_medications"):
        parts.append(f"Medications: {drugs['current_medications']}")
    if drugs.get("allergies"):
        parts.append(f"Allergies: {drugs['allergies']}")

    fhx = case_sheet.get("family_history") or {}
    fhx_bits = list(fhx.get("conditions") or [])
    if fhx.get("notes"):
        fhx_bits.append(fhx["notes"])
    if fhx_bits:
        parts.append("Family History: " + ", ".join(fhx_bits))

    ros = case_sheet.get("ros") or {}
    ros_items: list[str] = []
    for sys_items in ros.values():
        if isinstance(sys_items, list):
            ros_items.extend(sys_items)
    if ros_items:
        parts.append("ROS: " + ", ".join(ros_items[:6]))

    if lab_markers_summary and "No specific" not in lab_markers_summary:
        parts.append(f"Labs: {lab_markers_summary}")

    flattened = " | ".join(parts)
    words = flattened.split()
    if len(words) > max_words:
        flattened = " ".join(words[:max_words])
    return flattened


def _build_deterministic_synthesis(
    patient_context: dict[str, Any],
    top: VyadhiResult,
    second: VyadhiResult | None,
) -> str:
    """Construct a crisp, personalized 3-sentence clinical synthesis when Ollama falls back."""
    v_lower = top.vyadhi_name.lower()
    name = (patient_context.get("name") or "").strip()
    age_raw = patient_context.get("age")
    age_val = float(age_raw or 35)
    age_str = (
        str(int(age_val))
        if float(age_val).is_integer()
        else str(age_val)
    ) if age_raw is not None else ""
    sex = (patient_context.get("gender") or "").strip()
    is_preg = bool(patient_context.get("is_pregnant", False))

    if name and name.lower() != "anonymous":
        patient_ref = f"{name} ({age_str}y {sex})".strip() if (age_str or sex) else name
    else:
        patient_ref = f"this {age_str}y {sex} patient".strip()

    ritu_clean = _clean_ritu_label(str(patient_context.get("ritu") or ""))
    ritu_phrase = f" during {ritu_clean}" if ritu_clean else ""
    diff_note = f" over {second.vyadhi_name.split('(')[0].strip()} ({second.match_percentage:.1f}%)" if second else ""
    abnormal_labs = (patient_context.get("abnormal_labs") or "").strip()
    compact_labs = _compact_lab_summary(abnormal_labs, max_items=5)
    lab_clause = f"Abnormal biomarkers ({compact_labs})" if compact_labs else "Diagnostic biomarkers"

    if "prameha" in v_lower or "madhumeha" in v_lower:
        phenotype = (
            "Young/lean Krisha Pramehi (Vataja / potential Type 1 DM or LADA)"
            if (age_val < 30 or any(w in patient_context.get("lakshanas", "").lower() for w in ["krisha", "lean", "weight loss"]))
            else "Kapha-Meda dominant Sthula Pramehi vs. Pittaja-Vataja subtype"
        )
        preg_note = " In pregnancy, prioritize 75g OGTT/DIPSI to separate GDM from renal glycosuria." if is_preg else ""
        return (
            f"In {patient_ref}{ritu_phrase}, presentation aligns with Prameha / Madhumeha ({top.match_percentage:.1f}%{diff_note}) via Bahudrava Shleshma and Dasha Dushya dushti.\n"
            f"{lab_clause} guide subtyping into {phenotype} alongside urinalysis, HbA1c, and Fasting C-Peptide.{preg_note}\n"
            f"Immediately perform Mutra/Taila Bindu Pariksha, monofilament neuropathy check, and screen blood/urine ketones plus pH if glucose exceeds 250 mg/dL (DKA/HHS rule-out)."
        )
    if "amavata" in v_lower:
        lab_detail = (
            f"{lab_clause} confirm active systemic inflammation distinguishing Amavata from non-inflammatory Sandhivata, while warranting mimic checks for SLE overlap and Pandu."
            if abnormal_labs
            else "Prolonged morning stiffness (>60 min), symmetrical polyarthritis, and elevated CRP/ESR separate systemic Amavata from degenerative Sandhivata or SLE."
        )
        return (
            f"In {patient_ref}{ritu_phrase}, symmetrical joint stiffness and swelling align with Amavata ({top.match_percentage:.1f}%{diff_note}), driven by Ama-obstructed Vata (Srotovibandha) and Agnimandya.\n"
            f"{lab_detail}\n"
            f"Verify Jihva Pariksha (Samalepa coating) and DAS28 small-joint tenderness today, confirm Anti-CCP/ANA, and urgently rule out cardiac Hridgraha or septic monoarthritis."
        )
    if "visarpa" in v_lower:
        return (
            f"In {patient_ref}{ritu_phrase}, rapid centrifugal Pitta-Rakta-Twak spread (Drutagati) matches Visarpa ({top.match_percentage:.1f}%{diff_note}).\n"
            f"{lab_clause} assist in separating localized erysipelas or herpes zoster from deeper Agneya, Kardama, or Abhyantara Visarpa.\n"
            f"Pen-demarcate the erythema margin immediately and triage vitals for sepsis, shock, soft-tissue crepitus, or facial Hutchinson's sign."
        )
    if "pandu" in v_lower:
        return (
            f"In {patient_ref}{ritu_phrase}, Pitta-predominant Dhatu-shaithilya and Rasa-Rakta depletion match Pandu Roga ({top.match_percentage:.1f}%{diff_note}).\n"
            f"{lab_clause} guide stratification between Mridbhakshanajanya microcytic anemia, Pittaja/Kamala hemolysis, and megaloblastic deficiency via MCV, Ferritin, and Bilirubin.\n"
            f"Inspect conjunctiva, nailbeds, calf tenderness, and scleral icterus, and escalate urgently if Hb falls below 7.0 g/dL or dyspnea at rest develops."
        )
    if "amlapitta" in v_lower:
        return (
            f"In {patient_ref}{ritu_phrase}, Vidagdha Pitta in Amashaya producing Hrit-Kantha Daha and Amlodgara aligns with Amlapitta ({top.match_percentage:.1f}%{diff_note}).\n"
            f"{lab_clause} help separate Urdhwaga/Adhoga Amlapitta from palpable abdominal Gulma or hepato-biliary inflammation.\n"
            f"Before attributing retrosternal burning to Amlapitta, urgently exclude Acute Coronary Syndrome (ECG + Troponin) and GI hemorrhage alarms (melena or hematemesis)."
        )
    if "raktapitta" in v_lower:
        return (
            f"In {patient_ref}{ritu_phrase}, spontaneous non-traumatic bleeding driven by Ushna-Tikshna Pitta matches Raktapitta ({top.match_percentage:.1f}%{diff_note}).\n"
            f"{lab_clause} help differentiate single-tract Urdhwaga/Adhoga bleeding from severe Ubhayaga or Tiryag coagulopathy.\n"
            f"Verify orthostatic shock vitals immediately, obtain STAT CBC (Platelets) and PT/INR, and rule out airway-threatening hemoptysis or hematemesis."
        )
    if "gulma" in v_lower:
        return (
            f"In {patient_ref}{ritu_phrase}, localized abdominal distension and colicky pain align with Gulma ({top.match_percentage:.1f}%{diff_note}) centered on Vata obstruction.\n"
            f"{lab_clause} distinguish shifting spastic Vataja masses from fixed Ashmopama Sannipataja masses and female Rakta Gulma.\n"
            f"In reproductive-age females, obtain STAT Beta-hCG and pelvic USG prior to deep abdominal palpation to rule out pregnancy or ectopic gestation."
        )
    if "rajayakshma" in v_lower:
        return (
            f"In {patient_ref}{ritu_phrase}, progressive Dhatukshaya and chronic pulmonary features match Rajayakshma ({top.match_percentage:.1f}%{diff_note}).\n"
            f"{lab_clause} support staging Trirupa/Shadrupa vs. Ekadasha Rupa progression alongside Sputum AFB/CBNAAT and Chest X-Ray.\n"
            f"Immediately screen for hemoptysis (Raktashthivana) or AFB positivity and initiate urgent respiratory isolation and hospital workup if present."
        )
    if "jwara" in v_lower:
        return (
            f"In {patient_ref}{ritu_phrase}, fever with Santapa and Swedavrodha aligns with {top.vyadhi_name.split('(')[0].strip()} ({top.match_percentage:.1f}%{diff_note}).\n"
            f"{lab_clause} clarify Ama vs. Pachyamana/Nirama staging alongside cyclic Vishama periodicity and infectious mimics.\n"
            f"Examine tongue coating (Paridagdha Jihwa), spleen size, and Dengue/malaria/Widal markers, escalating urgently for sepsis or sensorium changes."
        )

    matched_str = ", ".join(top.matched_lakshanas[:3]) if top.matched_lakshanas else ", ".join(top.lakshanas[:3])
    return (
        f"In {patient_ref}{ritu_phrase}, matched Lakshanas ({matched_str}) align with {top.vyadhi_name} ({top.match_percentage:.1f}%{diff_note}) in {top.pradhana_dosha or top.citation}.\n"
        f"{lab_clause} cross-verify differential subtypes using the recommended panel ({', '.join(top.modern_markers[:3])}).\n"
        f"Complete targeted Ashtasthana and systemic physical examinations now, and exclude all listed emergency red flags prior to final staging."
    )


def _format_patient_prefix(patient_context: dict[str, Any]) -> str:
    """Build deterministic Python patient label so AyurParam never hallucinates name/gender."""
    case_sheet = patient_context.get("case_sheet") or {}
    demo = case_sheet.get("demographics") or {}
    name = (patient_context.get("name") or demo.get("name") or "").strip()
    age_raw = patient_context.get("age") if patient_context.get("age") is not None else demo.get("age")
    sex = (patient_context.get("gender") or demo.get("sex") or "").strip()
    age_str = (
        str(int(float(age_raw)))
        if age_raw is not None and float(age_raw).is_integer()
        else (str(age_raw) if age_raw is not None else "")
    )
    if name and name.lower() != "anonymous":
        if age_str or sex:
            return f"For {name} ({age_str}y {sex}): ".strip() + " "
        return f"For {name}: "
    return ""


def synthesize_clinical_insights(
    patient_context: dict[str, Any],
    top_vyadhis: list[VyadhiResult],
    lab_markers_summary: str = "",
    safety_summary: str = "",
    model_name: str = OLLAMA_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    timeout: float = 500.0,
    is_verified: bool = True,
) -> dict[str, Any]:
    """
    Generate a concise 3-line diagnostic & triage clinical_summary using Ollama /api/chat
    with JSON Schema constraints (SYNTHESIS_SCHEMA) + 1-shot example + deterministic fallback.
    """
    patient_name = (
        patient_context.get("name")
        or (patient_context.get("case_sheet") or {}).get("demographics", {}).get("name")
        or ""
    ).strip()
    patient_prefix = _format_patient_prefix(patient_context)

    exploratory = (not is_verified) or (not top_vyadhis)

    if exploratory:
        context_prompt = build_exploratory_ayurparam_prompt(
            patient_context=patient_context,
            lab_markers_summary=lab_markers_summary,
            safety_summary=safety_summary,
        )
        system_prompt = AYURPARAM_EXPLORATORY_SYSTEM_PROMPT
        few_shot_user = _FEW_SHOT_EXPLORATORY_USER
        few_shot_assistant = _FEW_SHOT_EXPLORATORY_ASSISTANT
    else:
        top = top_vyadhis[0]
        second = top_vyadhis[1] if len(top_vyadhis) > 1 else None
        context_prompt = build_ayurparam_prompt(
            patient_context=patient_context,
            top_vyadhis=top_vyadhis,
            lab_markers_summary=lab_markers_summary,
            safety_summary=safety_summary,
        )
        system_prompt = AYURPARAM_SYSTEM_PROMPT
        few_shot_user = _FEW_SHOT_VERIFIED_USER
        few_shot_assistant = _FEW_SHOT_VERIFIED_ASSISTANT

    try:
        url = f"{base_url.rstrip('/')}/api/chat"
        payload = {
            "model": model_name,
            "stream": False,
            "format": SYNTHESIS_SCHEMA,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": few_shot_user},
                {"role": "assistant", "content": few_shot_assistant},
                {"role": "user", "content": context_prompt},
            ],
            "options": {
                "temperature": 0.1,
                "top_p": 0.85,
                "repeat_penalty": 1.15,
                "num_ctx": 1536,
                "num_predict": 260,
            },
        }
        log.debug("AyurParam chat payload (exploratory=%s): %s", exploratory, payload)
        httpx_timeout = httpx.Timeout(connect=1.5, read=timeout, write=5.0, pool=2.0)
        with httpx.Client(timeout=httpx_timeout) as client:
            resp = client.post(url, json=payload)
            if resp.status_code == 200:
                data = resp.json()
                raw_content = (data.get("message") or {}).get("content", "").strip()
                done_reason = str(data.get("done_reason") or "").lower()
                try:
                    parsed = json.loads(raw_content) if raw_content else {}
                except Exception:
                    parsed = {}

                diag = str(parsed.get("diagnosis") or "").strip()
                lab_diff = str(parsed.get("lab_differential") or "").strip()
                bedside = str(parsed.get("bedside_exam_priority") or "").strip()

                if diag and lab_diff and bedside:
                    assembled_lines = [
                        f"{patient_prefix}{diag}",
                        lab_diff,
                        bedside,
                    ]
                    summary = "\n".join(assembled_lines)
                    is_valid, reason = validate_ayurparam_response(
                        summary,
                        patient_name=patient_name,
                        done_reason=done_reason,
                        exploratory=exploratory,
                    )
                    if is_valid:
                        return {
                            "status": "exploratory_success" if exploratory else "success",
                            "mode": "exploratory" if exploratory else "verified_samhita",
                            "is_exploratory": exploratory,
                            "model": model_name,
                            "clinical_summary": summary,
                            "structured_synthesis": {
                                "diagnosis": f"{patient_prefix}{diag}",
                                "lab_differential": lab_diff,
                                "bedside_exam_priority": bedside,
                            },
                            "flattened_prompt": context_prompt,
                            "is_fallback": False,
                        }
                    log.warning(
                        "AyurParam JSON rejected by guardrail (%s, exploratory=%s); switching to deterministic fallback.",
                        reason,
                        exploratory,
                    )
                else:
                    log.warning("AyurParam JSON missing required keys (exploratory=%s): %s", exploratory, raw_content[:120])
            else:
                log.warning("Ollama API returned HTTP %d: %s", resp.status_code, resp.text)
    except Exception as exc:
        log.info("Ollama unavailable/timed out (%s). Using deterministic diagnostic synthesis.", exc)

    if exploratory:
        fallback_summary = _build_exploratory_deterministic_synthesis(
            patient_context=patient_context,
            safety_summary=safety_summary,
        )
        return {
            "status": "exploratory_fallback",
            "mode": "exploratory",
            "is_exploratory": True,
            "model": "exploratory_triage_guardrail",
            "clinical_summary": fallback_summary,
            "flattened_prompt": context_prompt,
            "is_fallback": True,
        }

    fallback_summary = _build_deterministic_synthesis(
        patient_context=patient_context,
        top=top,
        second=second,
    )

    return {
        "status": "fallback_deterministic",
        "mode": "verified_samhita",
        "is_exploratory": False,
        "model": "authoritative_diagnostic_synthesis",
        "clinical_summary": fallback_summary,
        "flattened_prompt": context_prompt,
        "is_fallback": True,
    }
