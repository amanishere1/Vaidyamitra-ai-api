"""
main.py — VaidyaMitra FastAPI Server
====================================
Open-source, hallucination-free Ayurvedic Diagnosis, Examination & Red-Flag Triage CDSS.
Supports:
  - 8-Step Structured Clinical Case Sheet JSON (multipart/form-data field `case_sheet`)
    with safe defaults for all optional fields (partial forms never fail validation)
  - Optional PDF/TXT Lab Report upload (`lab_report`)
  - Backward-compatible flat Form fields (`age`, `gender`, `ritu`, `is_pregnant`, `is_lactating`, `lakshanas`)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

# Force 100% offline HuggingFace checks BEFORE importing transformers/rag_engine
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# Ensure backend directory is in sys.path
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from pydantic.fields import FieldInfo

load_dotenv(Path(__file__).parent / ".env")

from hinglish_synonyms import expand_hinglish_query
from rag_engine import (
    OLLAMA_MODEL,
    SIMILARITY_THRESHOLD,
    HybridSearchEngine,
    build_phase1_synthesis,
    check_and_warmup_ollama,
    flatten_case_sheet_summary,
    generate_differential_follow_ups,
    recalculate_differential_ranking,
    stream_clinical_insights,
    synthesize_clinical_insights,
)
from pdf_exporter import build_safe_pdf_filename, generate_clinical_record_pdf
from report_parser import LabReportData, parse_lab_report
from safety_engine import PatientProfile, SafetyEngine, SafetyReport

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("main")

log.info("Initializing VaidyaMitra search engine on main thread …")
rag_engine: HybridSearchEngine = HybridSearchEngine()
safety_engine: SafetyEngine = SafetyEngine()
log.info("VaidyaMitra core engines ready.")


def get_rag_engine() -> HybridSearchEngine:
    return rag_engine


# ── Pydantic 8-Step Clinical Case Sheet Schema (Safe Defaults for Partial Forms) ─

class DemographicsStep(BaseModel):
    name:           str = ""
    age:            float | None = None
    sex:            str = ""
    occupation:     str = ""
    location_desha: str = ""
    ritu:           str = ""
    is_pregnant:    bool = False
    is_lactating:   bool = False


class PresentingComplaintStep(BaseModel):
    complaint: str = ""
    duration:  str = ""


class HpcSocratesStep(BaseModel):
    site:                str = ""
    onset:               str = ""
    character:           list[str] = Field(default_factory=list)
    radiation:           str = ""
    associations:        str = ""
    periodicity:         str = ""
    aggravating_factors: str = ""
    relieving_factors:   str = ""
    severity:            int | None = None
    previous_treatments: str = ""


class PmhStep(BaseModel):
    conditions:         list[str] = Field(default_factory=list)
    surgeries:          str = ""
    infectious_history: str = ""


class DrugAllergyStep(BaseModel):
    current_medications: str = ""
    allergies:           str = ""


class FamilyHistoryStep(BaseModel):
    conditions: list[str] = Field(default_factory=list)
    notes:      str = ""


class SocialPersonalStep(BaseModel):
    exposures:       str = ""
    smoking_tobacco: str = ""
    alcohol:         str = ""
    diet_habits:     str = ""
    sleep_pattern:   str = ""
    adls_exercise:   str = ""
    travel_history:  str = ""
    sexual_history:  str = ""


class ReviewOfSystemsStep(BaseModel):
    general:      list[str] = Field(default_factory=list)
    cvs:          list[str] = Field(default_factory=list)
    respiratory:  list[str] = Field(default_factory=list)
    gi:           list[str] = Field(default_factory=list)
    gu:           list[str] = Field(default_factory=list)
    neurological: list[str] = Field(default_factory=list)


class CaseSheet8Step(BaseModel):
    demographics:         DemographicsStep = Field(default_factory=DemographicsStep)
    presenting_complaint: PresentingComplaintStep = Field(default_factory=PresentingComplaintStep)
    hpc_socrates:         HpcSocratesStep = Field(default_factory=HpcSocratesStep)
    pmh:                  PmhStep = Field(default_factory=PmhStep)
    drug_allergy:         DrugAllergyStep = Field(default_factory=DrugAllergyStep)
    family_history:       FamilyHistoryStep = Field(default_factory=FamilyHistoryStep)
    social_personal:      SocialPersonalStep = Field(default_factory=SocialPersonalStep)
    ros:                  ReviewOfSystemsStep = Field(default_factory=ReviewOfSystemsStep)


app = FastAPI(
    title="VaidyaMitra AI — Ayurvedic Diagnostic & Red-Flag Triage CDSS",
    version="2.0.0",
    description="8-Step Clinical Case Sheet Intake + Samhita Hybrid Search + Deterministic Red-Flag Triage Engine.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)


# ── Health & Info Endpoints ───────────────────────────────────────────────────

@app.get("/", tags=["Info"])
def root():
    return {
        "service": "VaidyaMitra Ayurvedic Diagnosis, Examination & Triage CDSS",
        "philosophy": "Final decision is YOURS, Vaidya. (निर्णयस्तु वैद्यस्य।)",
        "version": "2.0.0",
        "docs_url": "/docs",
        "status": "online",
    }


@app.get("/api/health", tags=["Info"])
def health_check():
    return {
        "status": "healthy",
        "mode": "diagnosis_examination_triage",
        "case_sheet_steps": 8,
        "rag_engine_ready": True,
        "indexed_vyadhis": len(rag_engine._payloads),
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "ollama_model": OLLAMA_MODEL,
        "offline_mode": True,
    }


@app.get("/api/health/warmup", tags=["Info"])
@app.get("/health/warmup", include_in_schema=False)
def health_warmup(preload: bool = False):
    """Check local Ollama availability and optionally pre-load AyurParam into VRAM (`keep_alive: 60m`)."""
    return check_and_warmup_ollama(preload=preload)


@app.post("/api/health/warmup", tags=["Info"])
@app.post("/health/warmup", include_in_schema=False)
def post_health_warmup(preload: bool = True):
    """Pre-load AyurParam into VRAM (`keep_alive: 60m`) for zero cold-start demo latency."""
    return check_and_warmup_ollama(preload=preload)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _split_symptoms(text: str) -> list[str]:
    tokens = re.split(r"[,;\n]+", text or "")
    return [t.strip() for t in tokens if t.strip()]


def _build_hybrid_query(
    sheet: CaseSheet8Step,
    legacy_lakshanas: str,
    lab_markers_text: str,
) -> str:
    """
    Build Hybrid Search (Qdrant + BM25) query from:
      PC + HPC/SOCRATES + Checked ROS + Parsed Lab PDF markers (+ flat lakshanas if supplied).
    """
    query_parts: list[str] = []

    # Step 2: Presenting Complaint + Duration
    pc = sheet.presenting_complaint
    if pc.complaint.strip():
        comp_str = pc.complaint.strip()
        if pc.duration.strip():
            comp_str += f" ({pc.duration.strip()})"
        query_parts.append(comp_str)

    # Step 3: HPC with SOCRATES (excluding previous treatments so drug names don't skew retrieval)
    hpc = sheet.hpc_socrates
    hpc_fragments = [
        hpc.site.strip(),
        hpc.onset.strip(),
        " ".join(c.strip() for c in hpc.character if c.strip()),
        hpc.radiation.strip(),
        hpc.associations.strip(),
        hpc.periodicity.strip(),
        hpc.aggravating_factors.strip(),
        hpc.relieving_factors.strip(),
    ]
    hpc_text = " ".join(frag for frag in hpc_fragments if frag)
    if hpc_text:
        query_parts.append(hpc_text)

    # Legacy flat lakshanas if passed outside case_sheet
    if legacy_lakshanas.strip():
        query_parts.append(legacy_lakshanas.strip())

    # Step 8: Checked ROS items across all 6 systems
    ros = sheet.ros
    checked_ros: list[str] = (
        list(ros.general)
        + list(ros.cvs)
        + list(ros.respiratory)
        + list(ros.gi)
        + list(ros.gu)
        + list(ros.neurological)
    )
    if checked_ros:
        query_parts.append(" ".join(item.strip() for item in checked_ros if item.strip()))

    # Parsed Lab Biomarkers
    if lab_markers_text and "No specific laboratory markers" not in lab_markers_text:
        query_parts.append(lab_markers_text)

    return " ".join(part for part in query_parts if part).strip()


# ── Core Analysis Endpoint ────────────────────────────────────────────────────

def _unwrap_param(val: Any, default: Any = None) -> Any:
    """Safely unwrap FastAPI Form/File defaults when analyze_patient_case is called directly in Python."""
    return default if isinstance(val, FieldInfo) else val


@app.post("/api/analyze", tags=["CDSS Triage & Diagnosis"])
def analyze_patient_case(
    case_sheet:   str | None         = Form(None, description="Structured 8-Step Clinical Case Sheet JSON string"),
    age:          float | None       = Form(None, description="Fallback/legacy patient age in years"),
    gender:       str | None         = Form(None, description="Fallback/legacy patient sex (female, male, other)"),
    ritu:         str | None         = Form(None, description="Fallback/legacy current Hindu Ritu"),
    is_pregnant:  bool               = Form(False, description="Fallback/legacy pregnancy flag"),
    is_lactating: bool               = Form(False, description="Fallback/legacy lactation flag"),
    lakshanas:    str | None         = Form(None, description="Fallback/legacy flat symptom string"),
    lab_report:   UploadFile | None  = File(None, description="Optional PDF or TXT laboratory report"),
):
    """
    Core Ayurvedic Diagnosis, Examination & Red-Flag Triage pipeline:
    1. Parse 8-Step Case Sheet JSON safely (defaulting any omitted fields) + merge flat fallbacks.
    2. Parse uploaded lab report (PDF/TXT) via PyMuPDF regex engine.
    3. Build Hybrid Search query from PC + HPC/SOCRATES + Checked ROS + Lab Biomarkers.
    4. Pass Demographics, PMH, Allergies, ROS Red Flags & Lab Markers into SafetyEngine.
    5. Flatten ONLY filled fields (<100 words) for AyurParam 2.9B synthesis.
    """
    case_sheet = _unwrap_param(case_sheet, None)
    age = _unwrap_param(age, None)
    gender = _unwrap_param(gender, None)
    ritu = _unwrap_param(ritu, None)
    is_pregnant = bool(_unwrap_param(is_pregnant, False))
    is_lactating = bool(_unwrap_param(is_lactating, False))
    lakshanas = _unwrap_param(lakshanas, None)
    lab_report = _unwrap_param(lab_report, None)

    # ── 1. Parse & Merge 8-Step Case Sheet JSON ───────────────────────────────
    raw_sheet_dict: dict[str, Any] = {}
    if case_sheet and case_sheet.strip():
        try:
            parsed_json = json.loads(case_sheet)
            if isinstance(parsed_json, dict):
                raw_sheet_dict = parsed_json
            else:
                raise HTTPException(status_code=400, detail="case_sheet must be a JSON object.")
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid case_sheet JSON syntax: {exc}")

    try:
        sheet = CaseSheet8Step.model_validate(raw_sheet_dict)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid case_sheet structure: {exc}")

    # Merge flat parameters when not explicitly provided inside case_sheet
    if sheet.demographics.age is None and age is not None:
        sheet.demographics.age = age
    if not sheet.demographics.sex and gender:
        sheet.demographics.sex = gender
    elif not sheet.demographics.sex:
        sheet.demographics.sex = "other"
    if not sheet.demographics.ritu and ritu:
        sheet.demographics.ritu = ritu
    if not sheet.demographics.is_pregnant and is_pregnant:
        sheet.demographics.is_pregnant = True
    if not sheet.demographics.is_lactating and is_lactating:
        sheet.demographics.is_lactating = True

    legacy_lakshanas_str = (lakshanas or "").strip()

    # ── 2. Lab Report Processing ──────────────────────────────────────────────
    lab_data: LabReportData | None = None
    lab_markers_text = ""
    effective_pregnancy = sheet.demographics.is_pregnant

    if lab_report is not None:
        try:
            content = lab_report.file.read()
            filename = lab_report.filename or "uploaded_report"
            lab_data = parse_lab_report(content, filename=filename)
            lab_markers_text = lab_data.to_summary_string()

            if lab_data.pregnancy_flag and not effective_pregnancy:
                effective_pregnancy = True
                sheet.demographics.is_pregnant = True
                log.info("Laboratory Beta-hCG detected: automatically enabled Pregnancy/Garbhini rule-out guards.")
        except Exception as exc:
            log.warning("Failed to parse uploaded lab report: %s", exc)

    # ── 3. Build & Expand Hybrid Search Query (Hinglish/Hindi -> Sanskrit + Clinical) ─
    raw_query = _build_hybrid_query(sheet, legacy_lakshanas_str, lab_markers_text)
    if not raw_query:
        raise HTTPException(
            status_code=400,
            detail="Please provide at least a Presenting Complaint, HPC/SOCRATES symptom details, ROS items, or a Lab Report.",
        )

    expanded_query, hinglish_expansions = expand_hinglish_query(raw_query)

    t_retrieval_start = time.perf_counter()
    results, is_verified, verification_flag = rag_engine.search_and_verify(
        query=expanded_query,
        top_k=5,
        threshold=SIMILARITY_THRESHOLD,
    )
    retrieval_ms = round((time.perf_counter() - t_retrieval_start) * 1000, 1)

    # ── 4. Pass Demographics, PMH, Allergies, ROS Red Flags & Labs to Triage Engine ─
    known_conditions = list(sheet.pmh.conditions)
    if lab_data:
        if lab_data.inflammatory_flag:
            known_conditions.append("inflammation")
        if lab_data.anemia_flag:
            known_conditions.append("pandu")
        if lab_data.bleeding_flag:
            known_conditions.append("raktapitta")
        if lab_data.diabetes_flag:
            known_conditions.append("prameha")
        if lab_data.dka_hhs_flag:
            known_conditions.append("dka_hhs_crisis")

    symptom_tokens = _split_symptoms(
        f"{sheet.presenting_complaint.complaint}; {legacy_lakshanas_str}; "
        f"{sheet.hpc_socrates.associations}; {' '.join(sheet.hpc_socrates.character)}"
    )

    patient_profile = PatientProfile(
        age=sheet.demographics.age,
        gender=sheet.demographics.sex.lower().strip() or "other",
        occupation=sheet.demographics.occupation,
        desha=sheet.demographics.location_desha,
        is_pregnant=effective_pregnancy,
        is_lactating=sheet.demographics.is_lactating,
        ritu=sheet.demographics.ritu or None,
        symptoms=symptom_tokens,
        known_conditions=known_conditions,
        pmh_conditions=sheet.pmh.conditions,
        surgeries=sheet.pmh.surgeries,
        infectious_history=sheet.pmh.infectious_history,
        current_medications=sheet.drug_allergy.current_medications,
        allergies=sheet.drug_allergy.allergies,
        family_history=sheet.family_history.conditions,
        social_history=sheet.social_personal.model_dump(),
        ros_checked=sheet.ros.model_dump(),
        severity=sheet.hpc_socrates.severity,
        onset=sheet.hpc_socrates.onset,
    )

    safety_report: SafetyReport = safety_engine.evaluate(
        patient=patient_profile,
        retrieved_vyadhis=results if is_verified else [],
        lab_report=lab_data,
        raw_query=expanded_query,
    )

    safety_highlights = [
        a.title for a in (safety_report.emergency_referrals + safety_report.rule_out_prompts)[:3]
    ]
    safety_summary_str = "; ".join(safety_highlights)
    abnormal_labs_str = lab_data.to_abnormal_summary_string() if lab_data else ""

    # ── 5. Instant Deterministic Phase 1 Synthesis + Differential Follow-Ups ─
    sheet_dict = sheet.model_dump()
    flattened_summary = flatten_case_sheet_summary(
        case_sheet=sheet_dict,
        lab_markers_summary=lab_markers_text,
        max_words=68,
    )

    patient_context = {
        "name": (sheet.demographics.name or "").strip(),
        "age": sheet.demographics.age,
        "gender": sheet.demographics.sex or "other",
        "location_desha": (sheet.demographics.location_desha or "").strip(),
        "ritu": sheet.demographics.ritu or "Not specified",
        "chief_complaint": (sheet.presenting_complaint.complaint or legacy_lakshanas_str or "").strip(),
        "duration": (sheet.presenting_complaint.duration or "").strip(),
        "is_pregnant": effective_pregnancy,
        "is_lactating": sheet.demographics.is_lactating,
        "lakshanas": expanded_query,
        "abnormal_labs": abnormal_labs_str,
        "safety_highlights": safety_highlights,
        "case_sheet": sheet_dict,
        "flattened_summary": flattened_summary,
    }

    follow_up_questions = generate_differential_follow_ups(
        top_vyadhis=results,
        raw_query=expanded_query,
        patient_context=patient_context,
        is_verified=is_verified,
    )

    # Phase 1 returns deterministic synthesis immediately (<400ms); UI streams live AyurParam via /api/analyze/stream
    synthesis = build_phase1_synthesis(
        patient_context=patient_context,
        top_vyadhis=results if is_verified else [],
        lab_markers_summary=lab_markers_text,
        safety_summary=safety_summary_str,
        is_verified=is_verified,
    )

    # ── 6. Assemble Clean Phase 1 Response ────────────────────────────────────
    serialized_matches = (
        [{**v.to_dict(), "base_match_percentage": v.match_percentage} for v in results]
        if is_verified
        else []
    )
    weak_candidates = (
        [{**v.to_dict(), "base_match_percentage": v.match_percentage} for v in results[:3]]
        if not is_verified
        else []
    )
    exploratory_mode = not is_verified

    stream_context = {
        "patient_context": {k: v for k, v in patient_context.items() if k != "case_sheet"},
        "top_matches": [
            {
                "id": m["id"],
                "vyadhi_name": m["vyadhi_name"],
                "pradhana_dosha": m.get("pradhana_dosha", ""),
                "match_percentage": m["match_percentage"],
                "citation": m.get("citation", ""),
                "matched_lakshanas": m.get("matched_lakshanas", []),
                "lakshanas": m.get("lakshanas", []),
                "modern_markers": m.get("modern_markers", []),
            }
            for m in serialized_matches[:3]
        ],
        "lab_markers_summary": lab_markers_text,
        "safety_summary": safety_summary_str,
        "is_verified": is_verified,
    }

    response_payload = {
        "status": "success",
        "mode": "exploratory_ayurparam" if exploratory_mode else "diagnosis_examination_triage",
        "exploratory_mode": exploratory_mode,
        "query": raw_query,
        "expanded_query": expanded_query,
        "hinglish_expansions": hinglish_expansions,
        "case_sheet": sheet_dict,
        "patient": {
            "name": sheet.demographics.name,
            "age": sheet.demographics.age,
            "gender": sheet.demographics.sex,
            "occupation": sheet.demographics.occupation,
            "location_desha": sheet.demographics.location_desha,
            "ritu": sheet.demographics.ritu,
            "is_pregnant": effective_pregnancy,
            "is_lactating": sheet.demographics.is_lactating,
            "lakshanas": raw_query,
        },
        "lab_report": lab_data.to_dict() if lab_data else None,
        "retrieval": {
            "is_verified": is_verified,
            "exploratory_mode": exploratory_mode,
            "verification_status": verification_flag,
            "similarity_threshold": SIMILARITY_THRESHOLD,
            "total_matches": len(serialized_matches),
            "matches": serialized_matches,
            "weak_candidates": weak_candidates,
        },
        "rag_result": {
            "is_verified": is_verified,
            "exploratory_mode": exploratory_mode,
            "verification_status": verification_flag,
            "unverified_reason": verification_flag if not is_verified else None,
            "similarity_threshold": SIMILARITY_THRESHOLD,
            "total_matches": len(serialized_matches),
            "top_matches": serialized_matches,
            "weak_candidates": weak_candidates,
            "clinical_synthesis": synthesis,
            "clinical_summary": synthesis.get("clinical_summary", ""),
        },
        "safety": safety_report.to_dict(),
        "safety_report": safety_report.to_dict(),
        "follow_up_questions": follow_up_questions,
        "clinical_synthesis": synthesis,
        "clinical_summary": synthesis.get("clinical_summary", ""),
        "telemetry": {
            "retrieval_ms": retrieval_ms,
            "model_name": OLLAMA_MODEL,
            "offline_mode": True,
        },
        "stream_context": stream_context,
    }

    return JSONResponse(content=response_payload)


@app.post("/analyze", include_in_schema=False)
def analyze_patient_case_alias(
    case_sheet:   str | None         = Form(None),
    age:          float | None       = Form(None),
    gender:       str | None         = Form(None),
    ritu:         str | None         = Form(None),
    is_pregnant:  bool               = Form(False),
    is_lactating: bool               = Form(False),
    lakshanas:    str | None         = Form(None),
    lab_report:   UploadFile | None  = File(None),
):
    return analyze_patient_case(
        case_sheet=case_sheet,
        age=age,
        gender=gender,
        ritu=ritu,
        is_pregnant=is_pregnant,
        is_lactating=is_lactating,
        lakshanas=lakshanas,
        lab_report=lab_report,
    )


def _extract_stream_args(payload: dict[str, Any]) -> dict[str, Any]:
    ctx_wrap = payload.get("stream_context") if isinstance(payload.get("stream_context"), dict) else payload
    patient_context = ctx_wrap.get("patient_context") or payload.get("patient_context") or {}
    if not patient_context and payload.get("case_sheet"):
        cs = payload["case_sheet"]
        demo = cs.get("demographics") or {}
        pc = cs.get("presenting_complaint") or {}
        patient_context = {
            "name": demo.get("name", ""),
            "age": demo.get("age"),
            "gender": demo.get("sex", ""),
            "ritu": demo.get("ritu", ""),
            "chief_complaint": pc.get("complaint", ""),
            "lakshanas": payload.get("query", ""),
            "case_sheet": cs,
        }

    raw_matches = ctx_wrap.get("top_matches") or payload.get("top_matches") or (payload.get("retrieval") or {}).get("matches") or []
    top_stubs = [
        SimpleNamespace(
            id=m.get("id", ""),
            vyadhi_name=m.get("vyadhi_name", ""),
            pradhana_dosha=m.get("pradhana_dosha", ""),
            match_percentage=float(m.get("match_percentage", 0.0)),
            citation=m.get("citation", ""),
            matched_lakshanas=m.get("matched_lakshanas", []),
            lakshanas=m.get("lakshanas", []),
            modern_markers=m.get("modern_markers", []),
        )
        for m in raw_matches[:3]
    ]
    return {
        "patient_context": patient_context,
        "top_vyadhis": top_stubs,
        "lab_markers_summary": str(ctx_wrap.get("lab_markers_summary") or ""),
        "safety_summary": str(ctx_wrap.get("safety_summary") or ""),
        "is_verified": bool(ctx_wrap.get("is_verified", bool(top_stubs))),
    }


@app.post("/api/analyze/stream", tags=["CDSS Triage & Diagnosis"])
@app.post("/analyze/stream", include_in_schema=False)
async def stream_ayurparam_synthesis(payload: dict[str, Any] = Body(...)):
    """
    Phase 2 SSE Streaming Endpoint: streams real-time AyurParam 2.9B synthesis tokens
    for Section 03 after Phase 1 (/api/analyze) renders deterministic triage results.
    """
    stream_args = _extract_stream_args(payload)

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    sentinel = object()
    cancel_event = threading.Event()

    def _safe_enqueue(val: Any):
        try:
            loop.call_soon_threadsafe(queue.put_nowait, val)
        except RuntimeError:
            pass

    def _worker():
        try:
            for chunk in stream_clinical_insights(**stream_args):
                if cancel_event.is_set():
                    break
                _safe_enqueue(chunk)
        except Exception as exc:
            log.warning("SSE synthesis worker error: %s", exc)
        finally:
            _safe_enqueue(sentinel)

    threading.Thread(target=_worker, daemon=True).start()

    async def _sse_generator():
        try:
            while True:
                item = await queue.get()
                if item is sentinel:
                    break
                yield item
        finally:
            cancel_event.set()

    return StreamingResponse(
        _sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/recalculate", tags=["CDSS Triage & Diagnosis"])
@app.post("/recalculate", include_in_schema=False)
def recalculate_differentials(payload: dict[str, Any] = Body(...)):
    """Live differential re-scoring from clinician Yes/No answers to Ask Patient Next questions."""
    matches = payload.get("matches") or []
    follow_up_questions = payload.get("follow_up_questions") or []
    answers = payload.get("answers") or {}
    updated = recalculate_differential_ranking(
        matches=matches,
        follow_up_questions=follow_up_questions,
        answers=answers,
    )
    return {"status": "success", "matches": updated}


@app.post("/api/export-pdf")
def export_clinical_record_pdf(payload: dict[str, Any] = Body(...)):
    """Generate and return a downloadable structured A4 PDF record of the patient's triage session."""
    if not isinstance(payload, dict) or (
        not payload.get("retrieval") and not payload.get("rag_result") and not payload.get("case_sheet")
    ):
        raise HTTPException(
            status_code=400,
            detail="Valid clinical analysis payload required to export PDF case record.",
        )

    pdf_bytes = generate_clinical_record_pdf(payload)
    filename = build_safe_pdf_filename(payload)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Access-Control-Expose-Headers": "Content-Disposition",
        },
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
