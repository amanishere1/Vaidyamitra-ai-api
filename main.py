"""
main.py — VaidyaMitra FastAPI Server
====================================
Open-source, hallucination-free Ayurvedic Clinical Decision Support System (CDSS).
Provides:
  - POST /api/analyze: Comprehensive CDSS analysis endpoint
  - GET  /api/health:  Backend system health status
  - GET  /:            Welcome and API documentation redirect
"""

from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

# Ensure backend directory is in sys.path
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Load environment variables
load_dotenv(Path(__file__).parent / ".env")

from rag_engine import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    SIMILARITY_THRESHOLD,
    HybridSearchEngine,
    synthesize_clinical_insights,
)
from report_parser import LabReportData, parse_lab_report
from safety_engine import PatientProfile, SafetyEngine, SafetyReport

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("main")

# Preload engine singletons on the main thread to avoid any threadpool contention
log.info("Initializing VaidyaMitra search engine on main thread …")
rag_engine: HybridSearchEngine = HybridSearchEngine()
safety_engine: SafetyEngine = SafetyEngine()
log.info("VaidyaMitra core engines ready.")


def get_rag_engine() -> HybridSearchEngine:
    return rag_engine


app = FastAPI(
    title="VaidyaMitra AI — Ayurvedic CDSS",
    version="1.0.0",
    description="Deterministic, hallucination-free Ayurvedic Clinical Decision Support System for qualified Vaidyas.",
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health & Info Endpoints ───────────────────────────────────────────────────

@app.get("/", tags=["Info"])
def root():
    return {
        "service": "VaidyaMitra Ayurvedic CDSS",
        "philosophy": "The Vaidya Decides. The AI Assists.",
        "version": "1.0.0",
        "docs_url": "/docs",
        "status": "online",
    }


@app.get("/api/health", tags=["Info"])
def health_check():
    return {
        "status": "healthy",
        "rag_engine_ready": True,
        "indexed_vyadhis": len(rag_engine._payloads),
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "ollama_model": OLLAMA_MODEL,
    }


# ── Core Analysis Endpoint ────────────────────────────────────────────────────

@app.post("/api/analyze", tags=["CDSS Analysis"])
def analyze_patient_case(
    age:          float              = Form(..., description="Patient age in years"),
    gender:       str                = Form(..., description="Patient gender (female, male, other)"),
    ritu:         str | None         = Form(None, description="Current Hindu Ritu (e.g. Hemanta, Shishira, Vasanta, Grishma, Varsha, Sharad)"),
    is_pregnant:  bool               = Form(False, description="Whether the patient is currently pregnant"),
    is_lactating: bool               = Form(False, description="Whether the patient is currently breastfeeding"),
    lakshanas:    str                = Form(..., description="Clinical symptoms, signs, and observations"),
    lab_report:   UploadFile | None  = File(None, description="Optional PDF or TXT laboratory report"),
):
    """
    Core Ayurvedic Clinical Decision Support pipeline (runs in FastAPI threadpool):
    1. Parse uploaded lab report (PDF/TXT) via PyMuPDF regex engine.
    2. Hybrid Search (Qdrant semantic + BM25) across Lakshanas and modern markers.
    3. Deterministic 6-layer Safety Guardrails (Pregnancy, Pediatric, Ritucharya, Anupana, Asadhya, Toxicity).
    4. Clinical Synthesis via AyurParam LLM or deterministic Samhita fallback.
    """
    # ── 1. Lab Report Processing ──────────────────────────────────────────────
    lab_data: LabReportData | None = None
    lab_markers_text = ""
    effective_pregnancy = is_pregnant

    if lab_report is not None:
        try:
            content = lab_report.file.read()
            filename = lab_report.filename or "uploaded_report"
            lab_data = parse_lab_report(content, filename=filename)
            lab_markers_text = lab_data.to_summary_string()

            # Automatic pregnancy confirmation if Beta-hCG positive in lab report
            if lab_data.pregnancy_flag and not effective_pregnancy:
                effective_pregnancy = True
                log.info("Laboratory Beta-hCG detected: automatically enabled Pregnancy safety layer.")
        except Exception as exc:
            log.warning("Failed to parse uploaded lab report: %s", exc)

    # ── 2. Build Query & Execute Hybrid Search ────────────────────────────────
    query_parts = [lakshanas.strip()]
    if lab_markers_text:
        query_parts.append(lab_markers_text)
    combined_query = " ".join(query_parts)

    results, is_verified, verification_flag = rag_engine.search_and_verify(
        query=combined_query,
        top_k=5,
        threshold=SIMILARITY_THRESHOLD,
    )

    # ── 3. Deterministic 6-Layer Safety Evaluation ────────────────────────────
    known_conditions = []
    if lab_data:
        if lab_data.inflammatory_flag:
            known_conditions.append("inflammation")
        if lab_data.anemia_flag:
            known_conditions.append("pandu")
        if lab_data.bleeding_flag:
            known_conditions.append("raktapitta")

    patient_profile = PatientProfile(
        age=age,
        gender=gender.lower().strip(),
        is_pregnant=effective_pregnancy,
        is_lactating=is_lactating,
        ritu=ritu,
        symptoms=_split_symptoms(lakshanas),
        known_conditions=known_conditions,
    )

    safety_report: SafetyReport = safety_engine.evaluate(
        patient=patient_profile,
        retrieved_vyadhis=results,
    )

    # ── 4. AyurParam LLM Clinical Synthesis ───────────────────────────────────
    patient_context = {
        "age": age,
        "gender": gender,
        "ritu": ritu or "Not specified",
        "is_pregnant": effective_pregnancy,
        "is_lactating": is_lactating,
        "lakshanas": lakshanas,
    }

    synthesis = synthesize_clinical_insights(
        patient_context=patient_context,
        top_vyadhis=results,
        lab_markers_summary=lab_markers_text,
    )

    # ── 5. Assemble Response ──────────────────────────────────────────────────
    response_payload = {
        "status": "success",
        "query": combined_query,
        "patient": {
            "age": age,
            "gender": gender,
            "ritu": ritu,
            "is_pregnant": effective_pregnancy,
            "is_lactating": is_lactating,
            "lakshanas": lakshanas,
        },
        "patient_context": {
            "age": age,
            "gender": gender,
            "ritu": ritu,
            "is_pregnant": effective_pregnancy,
            "is_lactating": is_lactating,
            "lakshanas": lakshanas,
        },
        "lab_report": lab_data.to_dict() if lab_data else None,
        "retrieval": {
            "is_verified": is_verified,
            "verification_status": verification_flag,
            "similarity_threshold": SIMILARITY_THRESHOLD,
            "total_matches": len(results),
            "matches": [v.to_dict() for v in results],
        },
        "rag_result": {
            "is_verified": is_verified,
            "verification_status": verification_flag,
            "unverified_reason": verification_flag if not is_verified else None,
            "similarity_threshold": SIMILARITY_THRESHOLD,
            "total_matches": len(results),
            "top_matches": [v.to_dict() for v in results],
            "clinical_synthesis": synthesis,
            "clinical_summary": synthesis.get("clinical_summary", ""),
        },
        "safety": safety_report.to_dict(),
        "safety_report": safety_report.to_dict(),
        "clinical_synthesis": synthesis,
        "clinical_summary": synthesis.get("clinical_summary", ""),
    }

    return JSONResponse(content=response_payload)


def _split_symptoms(text: str) -> list[str]:
    """Helper to split comma or newline separated symptoms."""
    tokens = re.split(r"[,;\n]+", text)
    return [t.strip() for t in tokens if t.strip()]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
