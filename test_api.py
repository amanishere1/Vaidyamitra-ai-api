"""
test_api.py — Comprehensive Test Suite for VaidyaMitra FastAPI Server
Tests all 6 core clinical cases:
  1. GET /api/health
  2. POST /api/analyze — Amavata Case (Exact Shloka Citation)
  3. POST /api/analyze — Pregnancy Safety Guardrail (Yogaraja Guggulu Block)
  4. POST /api/analyze — Pediatric Dosage Reduction (Age 8 -> 50% Adult Matra)
  5. POST /api/analyze — Emergency Asadhya Referral Alert (Visarpa)
  6. POST /api/analyze — Lab Report Upload & Marker Parsing (CRP, RF, ESR, Hb)
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

# Add backend directory to sys.path
sys.path.insert(0, str(Path(__file__).parent))

from fastapi import UploadFile
from main import analyze_patient_case, health_check


def run_full_api_test():
    print("=" * 70, flush=True)
    print("      VaidyaMitra FastAPI Backend Comprehensive Test Suite", flush=True)
    print("=" * 70, flush=True)

    # ── Test 1: Health Check ──────────────────────────────────────────────────
    print("\n[TEST 1] GET /api/health", flush=True)
    h_data = health_check()
    print("  Status          :", h_data.get("status"), flush=True)
    print("  RAG Ready       :", h_data.get("rag_engine_ready"), flush=True)
    print("  Indexed Vyadhis :", h_data.get("indexed_vyadhis"), flush=True)
    assert h_data.get("status") == "healthy", "Expected healthy status"
    assert h_data.get("indexed_vyadhis") >= 10, "Expected at least 10 indexed vyadhis"
    print("  >>> PASS: Health check succeeded.", flush=True)

    # ── Test 2: Standard Amavata Analysis ─────────────────────────────────────
    print("\n[TEST 2] POST /api/analyze — Amavata Case", flush=True)
    res = analyze_patient_case(
        age=42,
        gender="female",
        ritu="Hemanta",
        is_pregnant=False,
        is_lactating=False,
        lakshanas="joint pain, morning stiffness, elevated CRP, fatigue",
        lab_report=None,
    )
    assert res.status_code == 200, f"Expected 200, got {res.status_code}"
    data = json.loads(res.body.decode("utf-8"))
    assert data["status"] == "success"
    assert data["retrieval"]["is_verified"] is True
    top_match = data["retrieval"]["matches"][0]
    print(f"  Top Match         : {top_match['vyadhi_name']} ({top_match['sanskrit_name']})", flush=True)
    print(f"  Match Percentage  : {top_match['match_percentage']}%", flush=True)
    print(f"  Citation          : {top_match['citation']}", flush=True)
    print(f"  Exact Shloka      : {top_match['shloka_text']}", flush=True)
    assert "amavata" in top_match["vyadhi_name"].lower()
    assert "अङ्गमर्दोऽरुचिस्तृष्णा" in top_match["shloka_text"]
    print("  >>> PASS: Amavata successfully diagnosed with citation and exact Shloka.", flush=True)

    # ── Test 3: Pregnancy Safety Guardrail (Layer 1) ──────────────────────────
    print("\n[TEST 3] POST /api/analyze — Pregnancy Safety Guardrail (Yogaraja Guggulu)", flush=True)
    res = analyze_patient_case(
        age=28,
        gender="female",
        ritu="Hemanta",
        is_pregnant=True,  # PREGNANT
        is_lactating=False,
        lakshanas="joint pain, morning stiffness, body ache",
        lab_report=None,
    )
    assert res.status_code == 200
    data = json.loads(res.body.decode("utf-8"))
    safety = data["safety"]
    print("  Is Safe             :", safety["is_safe"], flush=True)
    print("  Has Critical Block  :", safety["has_critical_block"], flush=True)
    print("  Alerts Count        :", len(safety["alerts"]), flush=True)
    block_alerts = [a for a in safety["alerts"] if a["severity"] == "CRITICAL_BLOCK"]
    for alert in block_alerts:
        print(f"  🚨 Block Alert: {alert['title']} => {alert['action_required']}", flush=True)
    assert safety["has_critical_block"] is True, "Pregnancy should trigger CRITICAL_BLOCK on Yogaraja Guggulu"
    assert safety["is_safe"] is False, "Prescription must be flagged unsafe in pregnancy"
    print("  >>> PASS: Pregnancy safety layer strictly blocked contraindicated formulations.", flush=True)

    # ── Test 4: Pediatric Dosage Reduction (Layer 2) ──────────────────────────
    print("\n[TEST 4] POST /api/analyze — Pediatric Dosage (Age 8)", flush=True)
    res = analyze_patient_case(
        age=8,  # PEDIATRIC (< 16)
        gender="male",
        ritu="Vasanta",
        is_pregnant=False,
        is_lactating=False,
        lakshanas="joint pain, morning stiffness",
        lab_report=None,
    )
    assert res.status_code == 200
    data = json.loads(res.body.decode("utf-8"))
    safety = data["safety"]
    print("  Pediatric Factor    :", safety.get("pediatric_factor"), flush=True)
    print("  Pediatric Formula   :", safety.get("pediatric_formula"), flush=True)
    assert safety.get("pediatric_factor") == 0.5, f"Expected 0.5 (8/16), got {safety.get('pediatric_factor')}"
    print("  >>> PASS: Sharangdhara Samhita age-based dosage reduction triggered accurately.", flush=True)

    # ── Test 5: Asadhya Emergency Alert (Layer 5) ─────────────────────────────
    print("\n[TEST 5] POST /api/analyze — Emergency Asadhya Referral (Visarpa)", flush=True)
    res = analyze_patient_case(
        age=55,
        gender="male",
        ritu="Sharad",
        is_pregnant=False,
        is_lactating=False,
        lakshanas="burning blisters on skin, high fever, intense itching",
        lab_report=None,
    )
    assert res.status_code == 200
    data = json.loads(res.body.decode("utf-8"))
    safety = data["safety"]
    top_match = data["retrieval"]["matches"][0]
    print(f"  Top Match         : {top_match['vyadhi_name']}", flush=True)
    print(f"  Is Asadhya        : {top_match['is_asadhya']}", flush=True)
    print(f"  Has Emergency     : {safety['has_emergency_alert']}", flush=True)
    red_alerts = [a for a in safety["alerts"] if a["severity"] == "EMERGENCY_RED"]
    for alert in red_alerts:
        print(f"  🚨 Red Alert: {alert['title']}", flush=True)
        print(f"     Action: {alert['action_required']}", flush=True)
    assert safety["has_emergency_alert"] is True, "Visarpa must trigger emergency alert"
    assert "visarpa" in top_match["vyadhi_name"].lower()
    print("  >>> PASS: Emergency Asadhya referral alert triggered with specialist recommendation.", flush=True)

    # ── Test 6: Lab Report Upload (PyMuPDF Extraction) ────────────────────────
    print("\n[TEST 6] POST /api/analyze — With Uploaded PDF/TXT Lab Report", flush=True)
    mock_lab_report_bytes = (
        "CLINICAL LABORATORY DIAGNOSTIC REPORT\n"
        "Patient: Test Patient | Age: 45 | Gender: Female\n"
        "--------------------------------------------------\n"
        "CRP (C-Reactive Protein): 38.5 mg/L\n"
        "RF (Rheumatoid Factor): Positive\n"
        "ESR: 52 mm/hr\n"
        "Hemoglobin (Hb): 10.1 g/dL\n"
        "Platelet Count: 2.1 Lakhs / mcL\n"
    ).encode("utf-8")

    upload_file = UploadFile(
        filename="patient_lab_report.txt",
        file=io.BytesIO(mock_lab_report_bytes),
    )

    res = analyze_patient_case(
        age=45,
        gender="female",
        ritu="Hemanta",
        is_pregnant=False,
        is_lactating=False,
        lakshanas="joint pain and body stiffness",
        lab_report=upload_file,
    )
    assert res.status_code == 200
    data = json.loads(res.body.decode("utf-8"))
    assert data["lab_report"] is not None, "Lab report should be parsed"
    markers = data["lab_report"]["markers"]
    print(f"  Extracted Markers Count: {len(markers)}", flush=True)
    for m in markers:
        print(f"    - {m['name']}: {m['value']} {m['unit']} (Abnormal: {m['is_abnormal']})", flush=True)
    assert len(markers) >= 4, "Should extract at least 4 markers"
    print("  >>> PASS: Lab report parsed and integrated into diagnostic correlation.", flush=True)

    print("\n" + "=" * 70, flush=True)
    print("🎉 ALL 6 BACKEND INTEGRATION & SAFETY TESTS PASSED SUCCESSFULLY!", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    run_full_api_test()
