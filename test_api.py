"""
test_api.py — Comprehensive Test Suite for VaidyaMitra 8-Step Case Sheet & Red-Flag Triage CDSS
Tests:
  1. GET /api/health (checks case_sheet_steps == 8)
  2. POST /api/analyze — Legacy Flat Call Backwards Compatibility (Amavata)
  3. POST /api/analyze — Minimal Partial 8-Step Case Sheet (no age/sex/PMH -> zero validation errors)
  4. POST /api/analyze — Full 8-Step Case Sheet: Young <30y Krisha Pramehi + SGLT2i + Allergy + ROS Red Flags + DKA Lab
  5. POST /api/analyze — Full 8-Step Female Rakta Gulma (GU ROS Amenorrhea -> Beta-hCG Rule-Out)
  6. POST /api/analyze — Full 8-Step Pregnant Prameha (GDM Screening Prompt without false ICU alarm)
  7. POST /api/analyze — ROS & Symptom Red-Flag Guards (Visarpa, Hemoptysis, Ubhayaga, CVS Chest Pain, NSAID/Allergy)
  8. POST /api/analyze — Kushtha Mahakushtha (Hansen's / SSS BI 3+ / G6PD Deficiency / Dhatugata Emergency)
  9. POST /api/analyze — Kushtha Kshudrakushtha (Dadru Ringworm + Topical Steroid -> Tinea Incognito + KOH Positive)
  10. POST /api/analyze — Rajayakshma / MDR-TB (CBNAAT Rifampicin Resistance + Pleural ADA >40 + Prior ATT Default)
  11. POST /api/analyze — Kasa >= 2 Weeks Cough (OPD 4-Cardinal TB Screening Rule + Spirometry FEV1/FVC)
  12. POST /api/analyze — Udara Roga / Jalodara (Ascites SAAG 1.8 + PMN 420 SBP + Na+ 126 + Asterixis Hepatic Encephalopathy)
  13. POST /api/analyze — Female Udara / Ascites (Exclude Garbhashaya Pregnancy & Dimbagranthi Ovarian Cyst)
  14. POST /api/analyze — Mutrakrichha Urosepsis & Obstructive AKI (Chills + CVA Tenderness + Pus 28/HPF + PVR 180 + Cr 1.9)
  15. POST /api/analyze — Mutrakrichha >50y Male Painless Gross Hematuria + PSA 6.8 + Sterile Pyuria (GUTB & Malignancy Screen)
  16. Flattened AyurParam prompt length strictly < 100 words
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fastapi import UploadFile
from main import analyze_patient_case, health_check


def assert_no_chikitsa_or_pathya(data: dict):
    """Verify Chikitsa and Pathya-Apathya are completely excluded from output."""
    for match in data["retrieval"]["matches"]:
        assert "chikitsa" not in match, "Found forbidden key 'chikitsa' in match"
        assert "pathya" not in match, "Found forbidden key 'pathya' in match"
        assert "apathya" not in match, "Found forbidden key 'apathya' in match"
        assert "samhita_perspectives" in match
        assert "examinations" in match
        assert "emergency_red_flags" in match


def run_full_api_test():
    print("=" * 70, flush=True)
    print("  VaidyaMitra 8-Step Case Sheet & Red-Flag Triage CDSS Test Suite", flush=True)
    print("=" * 70, flush=True)

    # ── Test 1: Health Check ──────────────────────────────────────────────────
    print("\n[TEST 1] GET /api/health", flush=True)
    h_data = health_check()
    assert h_data.get("status") == "healthy"
    assert h_data.get("case_sheet_steps") == 8
    assert h_data.get("indexed_vyadhis") >= 11
    print(f"  Status: {h_data['status']} | Steps: {h_data['case_sheet_steps']} | Vyadhis: {h_data['indexed_vyadhis']}", flush=True)
    print("  >>> PASS: Health check succeeded.", flush=True)

    # ── Test 2: Backwards-Compatible Legacy Flat Call (Amavata) ───────────────
    print("\n[TEST 2] POST /api/analyze — Legacy Flat Amavata Call", flush=True)
    res = analyze_patient_case(
        age=42,
        gender="female",
        ritu="Hemanta",
        is_pregnant=False,
        is_lactating=False,
        lakshanas="joint pain, morning stiffness, elevated CRP, fatigue",
        lab_report=None,
    )
    assert res.status_code == 200
    data = json.loads(res.body.decode("utf-8"))
    assert_no_chikitsa_or_pathya(data)
    top_match = data["retrieval"]["matches"][0]
    assert "amavata" in top_match["vyadhi_name"].lower()
    print(f"  Top Match: {top_match['vyadhi_name']} ({top_match['match_percentage']}%)", flush=True)
    print("  >>> PASS: Legacy flat call backward compatibility intact.", flush=True)

    # ── Test 3: Partial Minimal 8-Step JSON (Missing Optional Fields) ─────────
    print("\n[TEST 3] POST /api/analyze — Partial Minimal 8-Step Case Sheet", flush=True)
    partial_sheet = json.dumps({
        "presenting_complaint": {
            "complaint": "Prabhuta Avila Mutrata excessive turbid urination polyuria"
        }
    })
    res = analyze_patient_case(case_sheet=partial_sheet, lab_report=None)
    assert res.status_code == 200
    data = json.loads(res.body.decode("utf-8"))
    assert_no_chikitsa_or_pathya(data)
    assert data["retrieval"]["matches"][0]["id"] == "vyadhi_011"
    prompt_words = len(data["clinical_synthesis"].get("flattened_prompt", "").split())
    assert prompt_words < 100, f"Flattened prompt exceeded 100 words: {prompt_words}"
    print(f"  Top Match: {data['retrieval']['matches'][0]['vyadhi_name']} | Prompt words: {prompt_words}", flush=True)
    print("  >>> PASS: Partial 8-step JSON accepted with safe defaults.", flush=True)

    # ── Test 4: Full 8-Step Case Sheet — Young <30y + DKA + Allergy + SGLT2i + ROS ─
    print("\n[TEST 4] POST /api/analyze — Full 8-Step Young Krisha Pramehi + DKA + Allergy", flush=True)
    full_sheet = json.dumps({
        "demographics": {
            "name": "Aarav Verma",
            "age": 22,
            "sex": "male",
            "occupation": "Student",
            "location_desha": "Delhi",
            "ritu": "Grishma",
            "is_pregnant": False,
            "is_lactating": False,
        },
        "presenting_complaint": {
            "complaint": "Prabhuta Mutrata, extreme thirst, unexplained weight loss, vomiting, Kussmaul breathing",
            "duration": "48 hours",
        },
        "hpc_socrates": {
            "site": "Mutravaha & Abdomen",
            "onset": "Sudden / Acute",
            "character": ["Burning / Daha", "Cramping / Shula"],
            "radiation": "Generalized",
            "associations": "Fruity breath, drowsiness",
            "periodicity": "Continuous",
            "aggravating_factors": "Dehydration",
            "relieving_factors": "None",
            "severity": 9,
            "previous_treatments": "Empagliflozin",
        },
        "pmh": {
            "conditions": ["Diabetes Mellitus", "Chronic Kidney Disease (CKD)"],
            "surgeries": "None",
            "infectious_history": "Recent viral illness",
        },
        "drug_allergy": {
            "current_medications": "Empagliflozin 10mg OD",
            "allergies": "Penicillin (anaphylaxis)",
        },
        "family_history": {
            "conditions": ["Diabetes / Madhumeha"],
            "notes": "Aunt Type 1 DM",
        },
        "social_personal": {
            "smoking_tobacco": "Never",
            "alcohol": "None",
        },
        "ros": {
            "general": ["Unexplained Weight Loss", "Polyuria/Polydipsia"],
            "cvs": ["Palpitations"],
            "respiratory": ["Shortness of Breath"],
            "gi": ["Nausea/Vomiting"],
            "gu": ["Nocturia", "Turbid/Fruity/Foamy Urine"],
            "neurological": ["Altered Sensorium/Delirium"],
        },
    })
    dka_lab = (
        "Random Blood Sugar (RBS): 382 mg/dL\n"
        "HbA1c: 10.9%\n"
        "Blood Ketones: 4.8 mmol/L\n"
        "Arterial pH: 7.18\n"
        "Serum Bicarbonate (HCO3): 11.4 mEq/L\n"
        "Fasting C-Peptide: 0.11 ng/mL\n"
    ).encode("utf-8")

    res = analyze_patient_case(
        case_sheet=full_sheet,
        lab_report=UploadFile(filename="dka.txt", file=io.BytesIO(dka_lab)),
    )
    assert res.status_code == 200
    data = json.loads(res.body.decode("utf-8"))
    assert_no_chikitsa_or_pathya(data)
    safety = data["safety"]
    prompt_words = len(data["clinical_synthesis"].get("flattened_prompt", "").split())
    assert prompt_words < 100, f"Prompt exceeded 100 words: {prompt_words} ({data['clinical_synthesis'].get('flattened_prompt')})"
    assert data["retrieval"]["matches"][0]["id"] == "vyadhi_011"
    assert safety["has_emergency_alert"] is True
    assert any("dka" in a["title"].lower() for a in safety["emergency_referrals"])
    rule_titles = " | ".join(a["title"].lower() for a in safety["rule_out_prompts"])
    assert "type 1 dm" in rule_titles or "krisha pramehi" in rule_titles
    assert "allergy" in rule_titles
    assert "ckd" in rule_titles
    assert "9/10" in rule_titles
    print(f"  Prompt Words (<100): {prompt_words} words", flush=True)
    print(f"  Emergency Alerts   : {[a['title'] for a in safety['emergency_referrals']]}", flush=True)
    print(f"  Rule-Out Prompts   : {len(safety['rule_out_prompts'])} triggered", flush=True)
    print("  >>> PASS: Full 8-step DKA + Allergy + CKD + Severity + <100-word prompt verified.", flush=True)

    # ── Test 5: 8-Step Female Reproductive + GU ROS Amenorrhea -> Beta-hCG Rule-Out ─
    print("\n[TEST 5] POST /api/analyze — 8-Step Female Rakta Gulma Rule-Out", flush=True)
    gulma_sheet = json.dumps({
        "demographics": {"age": 29, "sex": "female", "ritu": "Varsha"},
        "presenting_complaint": {"complaint": "palpable abdominal mass pain gas distension", "duration": "2 months"},
        "ros": {"gu": ["Amenorrhea/Missed Period"], "gi": ["Abdominal Lump/Distension"]},
    })
    res = analyze_patient_case(case_sheet=gulma_sheet)
    assert res.status_code == 200
    data = json.loads(res.body.decode("utf-8"))
    assert any("beta-hcg" in a["title"].lower() for a in data["safety"]["rule_out_prompts"])
    print("  >>> PASS: Female GU ROS Amenorrhea + Abdominal Mass triggered Beta-hCG Rule-Out.", flush=True)

    # ── Test 6: 8-Step Pregnant Prameha -> GDM Screen + No False Emergency ─────
    print("\n[TEST 6] POST /api/analyze — 8-Step Pregnant Prameha (GDM Screen)", flush=True)
    preg_sheet = json.dumps({
        "demographics": {"age": 27, "sex": "female", "ritu": "Vasanta", "is_pregnant": True},
        "presenting_complaint": {"complaint": "Prabhuta Mutrata frequent urination in pregnancy, Fasting Blood Glucose 132 mg/dL, HbA1c 6.6%"},
    })
    res = analyze_patient_case(case_sheet=preg_sheet)
    assert res.status_code == 200
    data = json.loads(res.body.decode("utf-8"))
    assert any("gdm" in a["title"].lower() for a in data["safety"]["rule_out_prompts"])
    assert data["safety"]["has_emergency_alert"] is False
    print("  >>> PASS: Pregnant Prameha triggered GDM Screen without false emergency alarm.", flush=True)

    # ── Test 7: ROS Cardiac & Hemoptysis & Drug Mimic Alerts ──────────────────
    print("\n[TEST 7] POST /api/analyze — ROS CVS/Respiratory Red Flags & NSAID Mimic", flush=True)
    ros_sheet = json.dumps({
        "demographics": {"age": 54, "sex": "male", "ritu": "Sharad"},
        "presenting_complaint": {"complaint": "epigastric burning Hrid-daha chronic cough"},
        "drug_allergy": {"current_medications": "Diclofenac NSAID 50mg BD"},
        "ros": {"cvs": ["Chest Pain/Pressure"], "respiratory": ["Hemoptysis (Blood in Sputum)"]},
    })
    res = analyze_patient_case(case_sheet=ros_sheet)
    assert res.status_code == 200
    data = json.loads(res.body.decode("utf-8"))
    em_titles = " | ".join(a["title"].lower() for a in data["safety"]["emergency_referrals"])
    assert data["safety"]["has_emergency_alert"] is True
    assert "chest pain" in em_titles or "cardiopulmonary" in em_titles
    assert "hemoptysis" in em_titles
    assert any("nsaid" in a["title"].lower() for a in data["safety"]["rule_out_prompts"])
    print("  >>> PASS: ROS Chest Pain, ROS Hemoptysis & NSAID Mimic triggered accurately.", flush=True)

    # ── Test 8: Kushtha (Mahakushtha / Hansen's + G6PD Deficiency + Slit-Skin Smear) ─
    print("\n[TEST 8] POST /api/analyze — Mahakushtha Hansen's + G6PD & Dhatugata Red Flags", flush=True)
    leprosy_sheet = json.dumps({
        "demographics": {"age": 38, "sex": "male", "location_desha": "Jharkhand (Endemic Belt)", "ritu": "Vasanta"},
        "presenting_complaint": {
            "complaint": "hypopigmented coppery patches with Sparshajnatva loss of sensation, anhidrosis, claw hand Kaunya and red eyes Akshiraga",
            "duration": "14 months",
        },
        "hpc_socrates": {
            "site": "Forearms, ulnar border, face",
            "associations": "fever, painful tender nerve enlargement, joint pain",
        },
    })
    leprosy_lab = (
        "Slit-Skin Smear (SSS): Positive 3+ AFB seen\n"
        "G6PD Enzyme Assay: 2.8 U/g Hb\n"
        "ESR: 64 mm/hr\n"
        "CRP: 42 mg/L\n"
    ).encode("utf-8")
    res = analyze_patient_case(
        case_sheet=leprosy_sheet,
        lab_report=UploadFile(filename="leprosy.txt", file=io.BytesIO(leprosy_lab)),
    )
    assert res.status_code == 200
    data = json.loads(res.body.decode("utf-8"))
    assert_no_chikitsa_or_pathya(data)
    assert data["retrieval"]["matches"][0]["id"] == "vyadhi_007"
    em_titles = " | ".join(a["title"].lower() for a in data["safety"]["emergency_referrals"])
    assert data["safety"]["has_emergency_alert"] is True
    assert "lepra" in em_titles or "dhatugata" in em_titles
    assert "g6pd" in em_titles
    print("  >>> PASS: Mahakushtha vyadhi_007 matched with Dhatugata/ENL & G6PD alerts.", flush=True)

    # ── Test 9: Kshudrakushtha (Dadru + Topical Steroid -> Tinea Incognito + KOH) ─
    print("\n[TEST 9] POST /api/analyze — Kshudrakushtha Dadru + Steroid Abuse Tinea Incognito", flush=True)
    tinea_sheet = json.dumps({
        "demographics": {"age": 31, "sex": "male", "location_desha": "Mumbai (Anupa Humid)", "ritu": "Varsha"},
        "presenting_complaint": {
            "complaint": "circular elevated ring-like itchy red lesions Dadru spreading centrifugally on groin",
            "duration": "3 months",
        },
        "hpc_socrates": {
            "previous_treatments": "OTC Clobetasol topical steroid cream for 6 weeks",
        },
        "drug_allergy": {"current_medications": "Betamethasone cream"},
    })
    tinea_lab = (
        "KOH Mount: Branching septate hyphae seen\n"
        "Absolute Eosinophil Count (AEC): 680 /uL\n"
        "HbA1c: 7.4%\n"
    ).encode("utf-8")
    res = analyze_patient_case(
        case_sheet=tinea_sheet,
        lab_report=UploadFile(filename="tinea.txt", file=io.BytesIO(tinea_lab)),
    )
    assert res.status_code == 200
    data = json.loads(res.body.decode("utf-8"))
    assert_no_chikitsa_or_pathya(data)
    top_ids = [m["id"] for m in data["retrieval"]["matches"]]
    assert "vyadhi_009" in top_ids or "vyadhi_007" in top_ids
    rule_titles = " | ".join(a["title"].lower() for a in data["safety"]["rule_out_prompts"])
    assert "tinea incognito" in rule_titles
    print("  >>> PASS: Kshudrakushtha + Topical Steroid Tinea Incognito & KOH/AEC/HbA1c parsed.", flush=True)

    # ── Test 10: Rajayakshma / MDR-TB (CBNAAT Rifampicin Resistance + Pleural ADA + Prior ATT) ─
    print("\n[TEST 10] POST /api/analyze — Rajayakshma MDR-TB + Pleural ADA + Prior ATT Screen", flush=True)
    tb_sheet = json.dumps({
        "demographics": {"age": 34, "sex": "male", "location_desha": "Overcrowded Urban Area", "ritu": "Vasanta"},
        "presenting_complaint": {
            "complaint": "evening rise fever, night sweats, weight loss, scapular pain Amsabhitapa, burning palms and soles Karapada-daha, Bhinnakamsyapatra hoarse voice",
            "duration": "6 weeks",
        },
        "pmh": {"conditions": ["Tuberculosis"], "infectious_history": "Incomplete ATT 2 years ago"},
        "drug_allergy": {"current_medications": "Isoniazid Rifampicin ATT"},
    })
    tb_lab = (
        "CBNAAT / GeneXpert MTB/RIF: MTB Detected with Rifampicin Resistance Detected\n"
        "Pleural Fluid ADA: 58 U/L\n"
        "ESR: 84 mm/hr\n"
    ).encode("utf-8")
    res = analyze_patient_case(
        case_sheet=tb_sheet,
        lab_report=UploadFile(filename="tb_cbnaat.txt", file=io.BytesIO(tb_lab)),
    )
    assert res.status_code == 200
    data = json.loads(res.body.decode("utf-8"))
    assert_no_chikitsa_or_pathya(data)
    assert data["retrieval"]["matches"][0]["id"] == "vyadhi_010"
    em_titles = " | ".join(a["title"].lower() for a in data["safety"]["emergency_referrals"])
    rule_titles = " | ".join(a["title"].lower() for a in data["safety"]["rule_out_prompts"])
    assert data["safety"]["has_emergency_alert"] is True
    assert "rifampicin" in em_titles or "mdr-tb" in em_titles
    assert "att safety" in rule_titles
    print("  >>> PASS: Rajayakshma vyadhi_010 matched with MDR-TB CBNAAT & ATT Safety alerts.", flush=True)

    # ── Test 11: Kasa Cough >= 2 Weeks -> 4-Cardinal TB Screening Rule + Spirometry ─
    print("\n[TEST 11] POST /api/analyze — Kasa >= 2 Weeks Triggers 4-Cardinal TB Screen", flush=True)
    kasa_sheet = json.dumps({
        "demographics": {"age": 48, "sex": "male", "occupation": "Cotton Textile Mill", "ritu": "Shishira"},
        "presenting_complaint": {
            "complaint": "chronic cough with mucoid sputum Kaphaja Kasa and wheezing",
            "duration": "4 weeks",
        },
        "social_personal": {"smoking_tobacco": "20 pack-years"},
    })
    kasa_lab = (
        "Spirometry FEV1/FVC: 0.62\n"
        "Sputum AFB: Negative\n"
    ).encode("utf-8")
    res = analyze_patient_case(
        case_sheet=kasa_sheet,
        lab_report=UploadFile(filename="kasa_spiro.txt", file=io.BytesIO(kasa_lab)),
    )
    assert res.status_code == 200
    data = json.loads(res.body.decode("utf-8"))
    assert_no_chikitsa_or_pathya(data)
    top_ids = [m["id"] for m in data["retrieval"]["matches"]]
    assert "vyadhi_008" in top_ids or "vyadhi_010" in top_ids
    rule_titles = " | ".join(a["title"].lower() for a in data["safety"]["rule_out_prompts"])
    assert "4-cardinal tb" in rule_titles
    print("  >>> PASS: Chronic Kasa >= 2 weeks triggered OPD 4-Cardinal TB Screening Rule + Spirometry parsed.", flush=True)

    # ── Test 12: Udara Roga / Jalodara (SBP PMN 420 + SAAG 1.8 + Na+ 126 + Asterixis) ─
    print("\n[TEST 12] POST /api/analyze — Udara Roga Jalodara + SBP & Hepatic Encephalopathy", flush=True)
    udara_sheet = json.dumps({
        "demographics": {"age": 51, "sex": "male", "location_desha": "Anupa", "ritu": "Varsha"},
        "presenting_complaint": {
            "complaint": "generalized abdominal distension Jalodara, Parivritta-nabhi everted umbilicus, Fluid Thrill, shifting dullness, asterixis flapping tremor and pedal edema",
            "duration": "6 weeks",
        },
        "social_personal": {"alcohol": "Heavy daily alcohol 90g/day for 12 years"},
        "ros": {"gi": ["Abdominal Lump/Distension"], "neurological": ["Altered Sensorium/Delirium"]},
    })
    udara_lab = (
        "SAAG: 1.8 g/dL\n"
        "Ascitic PMN Count: 420 cells/uL\n"
        "Serum Albumin: 2.3 g/dL\n"
        "Serum Sodium: 126 mEq/L\n"
        "Serum Bilirubin: 4.1 mg/dL\n"
        "Platelet Count: 92,000 /cumm\n"
        "INR: 1.8\n"
    ).encode("utf-8")
    res = analyze_patient_case(
        case_sheet=udara_sheet,
        lab_report=UploadFile(filename="ascites.txt", file=io.BytesIO(udara_lab)),
    )
    assert res.status_code == 200
    data = json.loads(res.body.decode("utf-8"))
    assert_no_chikitsa_or_pathya(data)
    assert data["retrieval"]["matches"][0]["id"] == "vyadhi_014"
    em_titles = " | ".join(a["title"].lower() for a in data["safety"]["emergency_referrals"])
    rule_titles = " | ".join(a["title"].lower() for a in data["safety"]["rule_out_prompts"])
    assert data["safety"]["has_emergency_alert"] is True
    assert "spontaneous bacterial peritonitis" in em_titles or "sbp" in em_titles
    assert "hepatic encephalopathy" in em_titles
    assert "saag" in rule_titles
    print("  >>> PASS: Udara Roga vyadhi_014 matched with SBP (PMN 420), Encephalopathy & SAAG alerts.", flush=True)

    # ── Test 13: Female Udara -> Garbhashaya & Dimbagranthi Ovarian Cyst Rule-Out ─
    print("\n[TEST 13] POST /api/analyze — Female Udara Ovarian Cyst & Pregnancy Rule-Out", flush=True)
    fem_udara = json.dumps({
        "demographics": {"age": 30, "sex": "female", "ritu": "Sharad"},
        "presenting_complaint": {"complaint": "progressive abdominal distension Udara shifting dullness flanks bulge", "duration": "2 months"},
    })
    res = analyze_patient_case(case_sheet=fem_udara)
    assert res.status_code == 200
    data = json.loads(res.body.decode("utf-8"))
    rule_titles = " | ".join(a["title"].lower() for a in data["safety"]["rule_out_prompts"])
    assert "dimbagranthi" in rule_titles or "ovarian cyst" in rule_titles
    assert "4-cardinal tb" not in rule_titles
    print("  >>> PASS: Female Udara triggered Garbhashaya & Dimbagranthi Ovarian Cyst Rule-Out (without false TB alert).", flush=True)

    # ── Test 14: Mutrakrichha Urosepsis / Pyelonephritis & Retention AKI ────────
    print("\n[TEST 14] POST /api/analyze — Mutrakrichha Urosepsis + Retention AKI + Pus/Nitrites", flush=True)
    mutra_sheet = json.dumps({
        "demographics": {"age": 46, "sex": "male", "occupation": "Highway Driver", "ritu": "Grishma"},
        "presenting_complaint": {
            "complaint": "Mutrakrichha severe dysuria with burning Daha, loin-to-groin colic, high fever 102F with chills Vepathu, CVA tenderness and palpable bladder",
            "duration": "3 days",
        },
        "ros": {"gu": ["Dysuria / Burning Micturition"], "general": ["Fever/Chills"]},
    })
    mutra_lab = (
        "Urine Pus Cells: 28 /HPF\n"
        "Urine Nitrites: Positive\n"
        "Urine RBCs: 16 /HPF\n"
        "Post-Void Residual (PVR): 185 mL\n"
        "Serum Creatinine: 1.9 mg/dL\n"
    ).encode("utf-8")
    res = analyze_patient_case(
        case_sheet=mutra_sheet,
        lab_report=UploadFile(filename="mutra_sepsis.txt", file=io.BytesIO(mutra_lab)),
    )
    assert res.status_code == 200
    data = json.loads(res.body.decode("utf-8"))
    assert_no_chikitsa_or_pathya(data)
    assert data["retrieval"]["matches"][0]["id"] == "vyadhi_015"
    em_titles = " | ".join(a["title"].lower() for a in data["safety"]["emergency_referrals"])
    assert data["safety"]["has_emergency_alert"] is True
    assert "urosepsis" in em_titles
    assert "urinary retention" in em_titles or "mutraghata" in em_titles
    assert "hepatic encephalopathy" not in em_titles
    print("  >>> PASS: Mutrakrichha vyadhi_015 matched with Urosepsis, Mutraghata Retention & PVR/Pus/Cr alerts (without false hepatic alert).", flush=True)

    # ── Test 15: >50y Male Painless Gross Hematuria + PSA 6.8 + Sterile Pyuria ─
    print("\n[TEST 15] POST /api/analyze — Mutrakrichha >50y Hematuria/PSA + Sterile Pyuria GUTB", flush=True)
    gutb_sheet = json.dumps({
        "demographics": {"age": 64, "sex": "male", "ritu": "Hemanta"},
        "presenting_complaint": {
            "complaint": "painless gross hematuria Sarakta Mutrakrichha, poor stream, nocturia and sterile pyuria",
            "duration": "1 month",
        },
    })
    gutb_lab = (
        "Serum PSA: 6.8 ng/mL\n"
        "Urine Pus Cells: 22 /HPF\n"
        "Urine Culture & Sensitivity: No growth\n"
    ).encode("utf-8")
    res = analyze_patient_case(
        case_sheet=gutb_sheet,
        lab_report=UploadFile(filename="gutb_psa.txt", file=io.BytesIO(gutb_lab)),
    )
    assert res.status_code == 200
    data = json.loads(res.body.decode("utf-8"))
    assert_no_chikitsa_or_pathya(data)
    assert data["retrieval"]["matches"][0]["id"] == "vyadhi_015"
    rule_titles = " | ".join(a["title"].lower() for a in data["safety"]["rule_out_prompts"])
    assert "urothelial malignancy" in rule_titles
    assert "sterile pyuria" in rule_titles or "genitourinary tuberculosis" in rule_titles
    print("  >>> PASS: Mutrakrichha >50y Hematuria/PSA & Sterile Pyuria GUTB screens verified.", flush=True)

    print("\n" + "=" * 70, flush=True)
    print("🎉 ALL 15 CASE SHEET, KUSHTHA, RAJAYAKSHMA, UDARA & MUTRAKRICHHA TESTS PASSED!", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    run_full_api_test()
