"""
safety_engine.py — Deterministic Diagnostic Triage & Red-Flag Guard Engine
=========================================================================
100% deterministic rule-based Diagnostic Triage, Rule-Out, and Red-Flag Safety Engine.
Zero LLM dependency. Zero Chikitsa/drug prescription outputs.

Accepts full 8-Step Case Sheet context:
  - Demographics (Age, Sex, Occupation, Desha/Location, Ritu, Pregnancy/Lactation)
  - PC & HPC (SOCRATES Severity 0-10, Onset)
  - PMH, Surgeries, Infectious History
  - Drug History (e.g., NSAIDs, Anticoagulants, Steroids, SGLT2i) & Documented Allergies
  - Family & Social History (Smoking, Alcohol, Exposures)
  - Checked Review of Systems (ROS) Red Flags (General, CVS, Resp, GI, GU, Neuro)
  - Lab Biomarkers (HbA1c, Glucose, Ketones, pH, HCO3, Osmolality, Beta-hCG, CRP, Platelets, Hb, AFB)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

log = logging.getLogger("safety_engine")


# ── Triage Severity & Layer Enums ─────────────────────────────────────────────

class AlertSeverity(str, Enum):
    EMERGENCY_RED       = "EMERGENCY_RED"       # CRITICAL EMERGENCY REFERRAL required immediately
    DIAGNOSTIC_RULE_OUT = "DIAGNOSTIC_RULE_OUT" # Mandatory differential / lab rule-out prompt
    WARNING             = "WARNING"             # Clinical diagnostic caution / allergy / mimic
    INFO                = "INFO"                # Contextual Samhita Nidana / Ritucharya correlation


class SafetyLayer(str, Enum):
    CRITICAL_EMERGENCY = "Critical Emergency Referral"
    PREGNANCY_FEMALE   = "Pregnancy & Female Diagnostic Rule-Out"
    AGE_PHENOTYPE      = "Age & Phenotype Triage"
    PMH_MED_ALLERGY    = "PMH, Medication Mimic & Allergy Triage"
    RITUCHARYA_NIDANA  = "Ritucharya & Desha Nidana Correlation"


@dataclass
class SafetyAlert:
    layer:            SafetyLayer
    severity:         AlertSeverity
    title:            str
    description:      str
    classical_source: str | None = None
    action_required:  str | None = None
    category:         str = "triage"

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer":            self.layer.value,
            "severity":         self.severity.value,
            "title":            self.title,
            "description":      self.description,
            "classical_source": self.classical_source,
            "action_required":  self.action_required,
            "category":         self.category,
        }


@dataclass
class PatientProfile:
    age:                 float | None = None
    gender:              str = "other"
    occupation:          str = ""
    desha:               str = ""
    is_pregnant:         bool = False
    is_lactating:        bool = False
    ritu:                str | None = None
    symptoms:            list[str] = field(default_factory=list)
    known_conditions:    list[str] = field(default_factory=list)
    pmh_conditions:      list[str] = field(default_factory=list)
    surgeries:           str = ""
    infectious_history:  str = ""
    current_medications: str = ""
    allergies:           str = ""
    family_history:      list[str] = field(default_factory=list)
    social_history:      dict[str, str] = field(default_factory=dict)
    ros_checked:         dict[str, list[str]] = field(default_factory=dict)
    severity:            int | None = None
    onset:               str = ""


@dataclass
class SafetyReport:
    triage_level:         str
    has_emergency_alert:  bool
    has_rule_out_prompts: bool
    is_safe:              bool
    alerts:               list[SafetyAlert] = field(default_factory=list)
    emergency_referrals:  list[SafetyAlert] = field(default_factory=list)
    rule_out_prompts:     list[SafetyAlert] = field(default_factory=list)
    environmental_notes:  list[SafetyAlert] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "triage_level":         self.triage_level,
            "has_emergency_alert":  self.has_emergency_alert,
            "has_rule_out_prompts": self.has_rule_out_prompts,
            "has_critical_block":   False,
            "is_safe":              self.is_safe,
            "alerts":               [a.to_dict() for a in self.alerts],
            "emergency_referrals":  [a.to_dict() for a in self.emergency_referrals],
            "rule_out_prompts":     [a.to_dict() for a in self.rule_out_prompts],
            "environmental_notes":  [a.to_dict() for a in self.environmental_notes],
        }


# ── Seasonal Nidana Knowledge Base (Purely Etiologic / Non-Drug) ──────────────

RITU_DIAGNOSTIC_CORRELATION: dict[str, dict[str, str]] = {
    "hemanta": {
        "dosha": "Kapha Sanchaya & Strong Jatharagni (Vata Cold Stress)",
        "clinical_note": "Early cold dry winter precipitates Vata-Kapha Sandhi stiffness (Amavata) and bronchial hyperreactivity.",
        "source": "Charaka Samhita, Sutrasthana 6/9-18",
    },
    "shishira": {
        "dosha": "Peak Cold / Vata-Kapha Accumulation",
        "clinical_note": "Cold/damp stress aggravates Kasa, joint stiffness (Amavata), and Prameha urinary frequency.",
        "source": "Charaka Samhita, Sutrasthana 6/19-21",
    },
    "vasanta": {
        "dosha": "Kapha Prakopa (Spring Liquefaction of Accumulated Kapha)",
        "clinical_note": "Natural Kapha liquefaction drives seasonal flares of Kaphaja Prameha, Kasa, Kaphaja Jwara, and Kushtha.",
        "source": "Charaka Samhita, Sutrasthana 6/22-26",
    },
    "grishma": {
        "dosha": "Vata Sanchaya & Pitta-Dehydration Stress",
        "clinical_note": "Ambient heat accelerates volume depletion — heightening HHS/DKA dehydration risk in Prameha and heat-triggered Raktapitta.",
        "source": "Charaka Samhita, Sutrasthana 6/27-32",
    },
    "varsha": {
        "dosha": "Vata Prakopa, Pitta Sanchaya & Natural Agnimandya",
        "clinical_note": "Monsoon weakens Jatharagni, triggering Ama accumulation (Amavata), Vataja Gulma spasms, and Vishama Jwara outbreaks.",
        "source": "Charaka Samhita, Sutrasthana 6/33-40",
    },
    "sharad": {
        "dosha": "Pitta Prakopa (Autumn Surge of Monsoon-Accumulated Pitta)",
        "clinical_note": "Natural Pitta-Rakta aggravation drives flares of Visarpa, Raktapitta, Amlapitta, and Pittaja Jwara.",
        "source": "Charaka Samhita, Sutrasthana 6/41-48",
    },
}


# ── Helpers ───────────────────────────────────────────────────────────────────

_NO_ALLERGY_TOKENS = {
    "", "nkda", "nka", "nil", "none", "n/a", "na", "no", "negative", "nothing",
    "no known drug allergies", "no known allergies", "no allergy", "no allergies",
}
_NO_ALLERGY_RE = re.compile(
    r"^(?:nkda|nka|nil|none|n/?a|no\s+(?:known\s+)?(?:drug\s+|food\s+|contrast\s+)?allerg\w*|negative|nothing|no)$",
    re.IGNORECASE,
)


def _has_documented_allergy(raw_allergies: str) -> bool:
    """Return True ONLY when a genuine allergen is documented (suppress NKDA / None / Negative)."""
    if not raw_allergies or not raw_allergies.strip():
        return False
    lower = raw_allergies.strip().lower()
    if any(kw in lower for kw in ("except", "allergic to", "reaction to")):
        return True
    cleaned = re.sub(r"[().!,;:\-]+", " ", lower).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned or cleaned in _NO_ALLERGY_TOKENS:
        return False
    if _NO_ALLERGY_RE.match(cleaned):
        return False
    if re.match(r"^(?:nkda|nka|nil|none|n/?a|no\s+(?:known\s+)?(?:drug\s+)?allerg)", cleaned, re.IGNORECASE):
        residual = re.sub(
            r"\b(?:nkda|nka|nil|none|n/?a|no|known|drug|food|contrast|allergy|allergies|negative|nothing)\b",
            "",
            cleaned,
        ).strip()
        if not residual:
            return False
    return True


def _extract_numeric(text: str, pattern: str) -> float | None:
    m = re.search(pattern, text, re.IGNORECASE)
    if not m:
        return None
    try:
        return float(re.sub(r"[,\s]", "", m.group(1)))
    except Exception:
        return None


def _has_any(text: str, phrases: list[str]) -> bool:
    return any(p in text for p in phrases)


# ── Core Diagnostic Triage Evaluator ──────────────────────────────────────────

class SafetyEngine:
    """
    100% deterministic Diagnostic Triage, Red-Flag Referral & Rule-Out Engine.
    """

    def evaluate(
        self,
        patient: PatientProfile,
        retrieved_vyadhis: list[Any],
        lab_report: Any | None = None,
        raw_query: str = "",
    ) -> SafetyReport:
        alerts: list[SafetyAlert] = []
        emergency_referrals: list[SafetyAlert] = []
        rule_out_prompts: list[SafetyAlert] = []
        environmental_notes: list[SafetyAlert] = []

        # Aggregate clinical text sources cleanly
        sym_joined = " ".join(patient.symptoms)
        ros_all: list[str] = []
        for items in (patient.ros_checked or {}).values():
            if isinstance(items, list):
                ros_all.extend(items)
        ros_joined = " ".join(ros_all)
        pmh_joined = " ".join(patient.pmh_conditions or [])
        fhx_joined = " ".join(patient.family_history or [])
        meds_lower = (patient.current_medications or "").lower()
        allergies_lower = (patient.allergies or "").lower()

        lab_summary = ""
        lab_markers: list[Any] = []
        if lab_report is not None:
            lab_summary = (
                getattr(lab_report, "summary", "")
                if isinstance(lab_report, dict)
                else lab_report.to_summary_string()
            )
            lab_markers = (
                lab_report.get("markers", [])
                if isinstance(lab_report, dict)
                else getattr(lab_report, "markers", [])
            )

        clinical_text = (
            f"{raw_query} {sym_joined} {ros_joined} {lab_summary}"
        ).lower()
        history_text = (
            f"{pmh_joined} {patient.surgeries} {patient.infectious_history} "
            f"{meds_lower} {fhx_joined}"
        ).lower()
        full_text = f"{clinical_text} {history_text}".lower()

        top_names = [getattr(v, "vyadhi_name", "").lower() for v in retrieved_vyadhis[:3]]
        primary_name = top_names[0] if top_names else ""
        top_v = retrieved_vyadhis[0] if retrieved_vyadhis else None

        seen_titles: set[str] = set()

        def _add_alert(alert: SafetyAlert):
            if alert.title in seen_titles:
                return
            seen_titles.add(alert.title)
            alerts.append(alert)
            if alert.severity == AlertSeverity.EMERGENCY_RED:
                emergency_referrals.append(alert)
            elif alert.severity in (AlertSeverity.DIAGNOSTIC_RULE_OUT, AlertSeverity.WARNING):
                rule_out_prompts.append(alert)
            else:
                environmental_notes.append(alert)

        def _lab_flag(attr: str) -> bool:
            if lab_report is None:
                return False
            if isinstance(lab_report, dict):
                return bool(lab_report.get(attr, False))
            return bool(getattr(lab_report, attr, False))

        def _marker_val(name_sub: str) -> float | None:
            for m in lab_markers:
                m_name = (m.get("name", "") if isinstance(m, dict) else getattr(m, "name", "")).lower()
                if name_sub in m_name:
                    val = m.get("numeric_value") if isinstance(m, dict) else getattr(m, "numeric_value", None)
                    if val is not None:
                        return float(val)
            return None

        glucose_val = (
            _marker_val("glucose")
            or _extract_numeric(clinical_text, r"(?:rbs|fpg|fbs|ppbs|glucose|blood\s+sugar)[\s:=><]*(\d{2,4}(?:\.\d+)?)")
        )
        ketones_val = _marker_val("ketone") or _extract_numeric(clinical_text, r"(?:ketones?|beta[- ]?hydroxybutyrate)[\s:=><]*(\d+(?:\.\d+)?)")
        ph_val = _marker_val("ph") or _extract_numeric(clinical_text, r"(?:arterial\s+ph|venous\s+ph|\bph\b)[\s:=<]*(\d\.\d{1,2})")
        hco3_val = _marker_val("bicarbonate") or _extract_numeric(clinical_text, r"(?:hco3|bicarbonate)[\s:=<]*(\d+(?:\.\d+)?)")
        osmolality_val = _marker_val("osmolality") or _extract_numeric(clinical_text, r"(?:osmolality)[\s:=>]*(\d{3}(?:\.\d+)?)")
        hb_val = _marker_val("hemoglobin") or _extract_numeric(clinical_text, r"(?:\bhb\b|hemoglobin)[\s:=<]*(\d+(?:\.\d+)?)")
        plt_val = _marker_val("platelet")
        inr_val = _marker_val("pt / inr") or _extract_numeric(clinical_text, r"(?:\binr\b)[\s:=>]*(\d+(?:\.\d+)?)")
        cpep_val = _marker_val("c-peptide") or _extract_numeric(clinical_text, r"(?:c[- ]?peptide)[\s:=<]*(\d+(?:\.\d+)?)")
        g6pd_val = _marker_val("g6pd") or _extract_numeric(clinical_text, r"(?:g6pd(?:\s+enzyme)?)[\s:=<]*(\d+(?:\.\d+)?)")
        eos_val = _marker_val("eosinophil") or _extract_numeric(clinical_text, r"(?:aec|eosinophils?)[\s:=>]*(\d+(?:\.\d+)?)")
        pmn_val = _marker_val("ascitic pmn") or _extract_numeric(clinical_text, r"(?:ascitic\s+(?:fluid\s+)?(?:pmn|neutrophils?)(?:\s+count)?|\bpmns?(?:\s+count)?)[\s:=>]*(\d+(?:\.\d+)?)")
        na_val = _marker_val("sodium") or _extract_numeric(clinical_text, r"(?:serum\s+sodium|\bsodium\b|\bna\+?)[\s:=<]*(\d{2,3}(?:\.\d+)?)")
        creat_val = _marker_val("creatinine") or _extract_numeric(clinical_text, r"(?:creatinine)[\s:=>]*(\d+(?:\.\d+)?)")
        psa_val = _marker_val("serum psa") or _extract_numeric(clinical_text, r"(?:serum\s+psa|\bpsa\b)[\s:=>]*(\d+(?:\.\d+)?)")
        pvr_val = _marker_val("post-void residual") or _extract_numeric(clinical_text, r"(?:post[- ]?void\s+residual|\bpvr\b)[\s:=>]*(\d+(?:\.\d+)?)")
        pus_val = _marker_val("urine pus cells") or _extract_numeric(clinical_text, r"(?:pus\s+cells)[\s:=>]*(\d+(?:\.\d+)?)")
        spo2_val = _extract_numeric(clinical_text, r"(?:spo2|o2\s*sat|oxygen\s+saturation)[\s:=<]*(\d{2,3})")

        # ======================================================================
        # LAYER 1: CRITICAL EMERGENCY REFERRAL (Red-Flag & ROS Crisis Guards)
        # ======================================================================

        # 1A. DKA / HHS Crisis Guard (Prameha / Hyperglycemia / SGLT2i Euglycemic DKA)
        has_ketones_pos = _lab_flag("dka_hhs_flag") or _has_any(clinical_text, [
            "ketone positive", "ketones positive", "urine ketone", "blood ketone", "ketonuria",
            "ketonemia", "fruity breath", "fruity odor", "acetone breath", "kussmaul", "dka", "ketoacidosis"
        ]) or (ketones_val is not None and ketones_val >= 3.0)
        has_acidosis = (ph_val is not None and ph_val < 7.30) or (hco3_val is not None and hco3_val < 18.0) or ("acidosis" in clinical_text)
        has_dka_symptoms = _has_any(clinical_text, [
            "kussmaul", "fruity breath", "nausea/vomiting", "vomiting", "abdominal pain",
            "altered sensorium", "drowsy", "confusion"
        ])
        on_sglt2 = _has_any(meds_lower, ["empagliflozin", "dapagliflozin", "canagliflozin", "sglt2", "jardiance", "forxiga"])

        if (glucose_val is not None and glucose_val >= 600.0) or (osmolality_val is not None and osmolality_val > 320.0) or ("hhs" in clinical_text and "hyperosmolar" in clinical_text):
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY,
                severity=AlertSeverity.EMERGENCY_RED,
                title="CRITICAL EMERGENCY REFERRAL: Hyperosmolar Hyperglycemic State (HHS Crisis)",
                description=(
                    f"Severe hyperosmolar crisis indicators detected "
                    f"(Glucose: {glucose_val or 'Elevated'} mg/dL, Osmolality: {osmolality_val or '>320'} mOsm/kg)."
                ),
                classical_source="Prameha Asadhya Crisis / Acute Target-Organ Red Flag",
                action_required="URGENT HOSPITAL / ICU REFERRAL: Immediate IV 0.9% NaCl resuscitation, electrolytes, and insulin protocol.",
                category="emergency",
            ))
        elif has_ketones_pos or has_acidosis or (glucose_val is not None and glucose_val > 250.0 and has_dka_symptoms) or ("dka" in clinical_text):
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY,
                severity=AlertSeverity.EMERGENCY_RED,
                title="CRITICAL EMERGENCY REFERRAL: Diabetic Ketoacidosis (DKA Crisis)",
                description=(
                    f"DKA triage threshold triggered (Glucose: {glucose_val or '>250'} mg/dL"
                    f"{f', pH: {ph_val}' if ph_val else ''}"
                    f"{f', HCO3: {hco3_val}' if hco3_val else ''}"
                    f"{f', Ketones: {ketones_val}' if ketones_val else ''})."
                ),
                classical_source="Vataja / Krisha Pramehi Acute Metabolic Crisis",
                action_required="URGENT EMERGENCY / ICU REFERRAL: STAT ABG, serum electrolytes/anion gap, IV fluids & continuous insulin.",
                category="emergency",
            ))
        elif on_sglt2 and _has_any(clinical_text, ["vomiting", "nausea", "abdominal pain", "fatigue"]):
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY,
                severity=AlertSeverity.EMERGENCY_RED,
                title="CRITICAL TRIAGE ALERT: Suspected Euglycemic DKA on SGLT2 Inhibitor",
                description="Patient taking SGLT2 inhibitor with vomiting/abdominal pain/malaise — can develop severe ketoacidosis despite normal/moderately elevated glucose (<250 mg/dL).",
                classical_source="Drug-Induced Metabolic Ketoacidosis Screen",
                action_required="STAT Blood/Urine Ketones, Venous Blood Gas (pH/HCO3) & Anion Gap immediately.",
                category="emergency",
            ))

        # 1B. Hypoglycemia & Prameha Acute Target-Organ Crisis
        has_hypoglycemia = _lab_flag("hypoglycemia_flag") or (glucose_val is not None and glucose_val < 54.0) or _has_any(clinical_text, ["severe hypoglycemia", "neuroglycopenia"])
        has_target_organ_crisis = _has_any(clinical_text, [
            "sudden vision loss", "sudden vision changes", "foot gangrene", "charcot foot", "wet gangrene"
        ])
        if has_hypoglycemia or has_target_organ_crisis:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY,
                severity=AlertSeverity.EMERGENCY_RED,
                title="CRITICAL EMERGENCY REFERRAL: Acute Glycemic / Neuro-Vascular Target-Organ Crisis",
                description="Severe hypoglycemia (<54 mg/dL) or sudden vision changes / acute diabetic limb necrosis detected in symptoms or Neuro ROS.",
                classical_source="Prameha Upadrava / Target-Organ Emergency Guard",
                action_required="STAT Emergency Stabilization (IV Dextrose if hypoglycemic; Urgent Ophthalmic/Vascular/Neurological referral).",
                category="emergency",
            ))

        # 1C. Hemoptysis / Pulmonary Bleed / Active & Drug-Resistant TB / Effusion Crisis
        has_hemoptysis = _has_any(clinical_text, [
            "hemoptysis", "haemoptysis", "raktashthivana", "shonitachhardi", "blood in sputum",
            "coughing blood", "blood-streaked sputum", "खांसी में खून", "शोणितच्छर्दन"
        ])
        ada_val = _marker_val("ada") or _extract_numeric(clinical_text, r"(?:(?:pleural|ascitic)(?:\s+fluid)?\s+ada|ada)[\s:=>]*(\d+(?:\.\d+)?)")
        has_tb_pos = (
            _lab_flag("tb_positive_flag")
            or _lab_flag("rif_resistant_tb_flag")
            or (_lab_flag("infection_flag") and ("afb" in clinical_text and any(k in clinical_text for k in ["positive", "seen", "1+", "2+", "3+", "4+"])))
            or ("mtb detected" in clinical_text and "not detected" not in clinical_text)
            or (ada_val is not None and ada_val > 40.0)
        )
        has_rajayakshma_crisis = ("rajayakshma" in primary_name and getattr(top_v, "is_asadhya", False) and _has_any(full_text, [
            "cachexia", "wasting", "shosha", "atisara", "ekadasha", "tuberculosis",
            "shunamushkodaram", "urdhwashwasa", "mamsa-bala-kshaya", "kshayaja"
        ]))
        has_pleural_effusion_crisis = _has_any(clinical_text, [
            "trepopnea", "stony dullness", "tracheal shift", "status asthmaticus", "urastoya"
        ])

        if _lab_flag("rif_resistant_tb_flag") or _has_any(clinical_text, ["rifampicin resistance detected", "rifampicin resistant", "mdr-tb", "dr-tb"]):
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY,
                severity=AlertSeverity.EMERGENCY_RED,
                title="CRITICAL EMERGENCY REFERRAL: Rifampicin-Resistant / MDR-TB Detected (CBNAAT/GeneXpert)",
                description="Molecular CBNAAT/GeneXpert indicates Rifampicin-resistant Mycobacterium tuberculosis — immediate NTEP DR-TB center respiratory isolation & MGIT Drug Susceptibility Testing mandatory.",
                classical_source="NTEP DR-TB & Rajayakshma Aupasargika Contagion Protocol",
                action_required="URGENT NTEP DR-TB CENTER REFERRAL: Immediate airborne isolation, MGIT Liquid Culture/DST, baseline LFT/ECG/electrolytes & household contact screening.",
                category="emergency",
            ))
        elif has_hemoptysis or has_tb_pos or has_rajayakshma_crisis or has_pleural_effusion_crisis:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY,
                severity=AlertSeverity.EMERGENCY_RED,
                title="CRITICAL EMERGENCY REFERRAL: Pulmonary Hemoptysis / Active TB (Rajayakshma) / Pleural Crisis",
                description=(
                    "Active hemoptysis (Raktashthivana/Kshataja-Kshayaja), positive Sputum AFB/CBNAAT/Pleural ADA (>40 U/L), "
                    "Ma.Ni. 10 Asadhya cachexia/Shunamushkodaram, or massive effusion/Status asthmaticus detected."
                ),
                classical_source="Madhava Nidana 10-11, Charaka Chikitsa 8 & NTEP TB Emergency Protocol",
                action_required="URGENT HOSPITAL / NTEP REFERRAL: Airway/SpO2 stabilization, respiratory mask isolation, 2 Sputum AFB + CBNAAT (GeneXpert), Chest X-Ray PA & Thoracentesis (Light's Criteria/ADA) if effusion.",
                category="emergency",
            ))

        # 1J. OPD Red-Flag Screening Rule: 4 Cardinal TB Symptoms for Cough >= 2 Weeks
        is_resp_match = "kasa" in primary_name or "rajayakshma" in primary_name or "respiratory" in primary_name
        has_cough_cues = is_resp_match or _has_any(clinical_text, ["cough", "kasa", "खांसी", "sputum", "bronchitis", "asthma", "wheez"])
        has_chronic_cough_duration = _has_any(clinical_text, [
            "2 weeks", ">=2 weeks", ">2 weeks", "3 weeks", "4 weeks", "weeks",
            "month", "months", "year", "years", "evening fever", "evening rise",
            "night sweats", "weight loss", "tb contact", "amenorrhea", "oligomenorrhea"
        ])
        if has_cough_cues and has_chronic_cough_duration and not has_tb_pos:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY if "evening" in clinical_text or "night sweats" in clinical_text or "weight loss" in clinical_text else SafetyLayer.PMH_MED_ALLERGY,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title="OPD 4-CARDINAL TB SCREENING RULE (Cough >= 2 Weeks / Chronic Respiratory Presentation)",
                description=(
                    "Mandatory OPD screening for any cough >= 2 weeks: screen 4 Cardinal TB / Rajayakshma Symptoms "
                    "(Cough >=2 wks, Evening rise of fever, Night sweats, Unexplained weight loss), plus hemoptysis, household/workplace TB contact (Aupasargika), Artava-kshaya (amenorrhea), and smoking pack-years."
                ),
                classical_source="OPD TB Screening Rule & Charaka Chikitsa 18 (Kasa -> Rajayakshma Transition)",
                action_required="Order 2 Sputum Smear AFB (Spot & Early Morning ZN/LED-FM), 1st-line CBNAAT (GeneXpert) & Chest X-Ray PA BEFORE labeling benign Chronic Bronchitis/Asthma.",
                category="rule_out",
            ))

        # 1D. Ubhayaga / Tiryag Bleeding & Hemorrhagic Shock (Symptoms, GI/GU ROS, OR Platelets/INR)
        has_upper_bleed = _has_any(clinical_text, ["epistaxis", "hematemesis", "hemoptysis", "nosebleed", "bleeding from mouth", "urdhva"])
        has_lower_bleed = _has_any(clinical_text, ["hematuria", "melena", "hematochezia", "bleeding per rectum", "menorrhagia", "adhoga", "abnormal vaginal bleed"])
        has_ubhayaga = _has_any(clinical_text, ["ubhayaga", "tiryag", "multiple orifices", "wet purpura", "kunapagandhi", "non-clotting"]) or (has_upper_bleed and has_lower_bleed)
        has_bleed_lab_crisis = (plt_val is not None and plt_val < 50000.0) or (inr_val is not None and inr_val > 2.5)
        if has_ubhayaga or has_bleed_lab_crisis:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY,
                severity=AlertSeverity.EMERGENCY_RED,
                title="CRITICAL EMERGENCY REFERRAL: Ubhayaga Raktapitta / Hemorrhagic Crisis",
                description=(
                    f"Multi-tract bleeding (GI/GU/Upper airway hemorrhage) or severe hemostatic failure detected "
                    f"({f'Platelets: {plt_val:,.0f}/mcL ' if plt_val and plt_val < 50000 else ''}"
                    f"{f'INR: {inr_val} ' if inr_val and inr_val > 2.5 else ''})."
                ),
                classical_source="Charaka Chikitsa 4 / Madhava Nidana 9 (Ubhayaga Raktapitta Asadhya)",
                action_required="STAT EMERGENCY HOSPITALIZATION: Cross-match PRBC/Platelets, IV crystalloids, and Urgent GI/Hematology evaluation.",
                category="emergency",
            ))

        # 1E. Acute Chest Pain / CVS & Respiratory Distress / Neurologic Red Flags
        has_cvs_red_flag = _has_any(clinical_text, [
            "acute chest pain", "chest pain", "chest pain/pressure", "crushing chest",
            "radiating to left arm", "radiating to jaw", "angina", "pericardial",
            "hridgraha", "orthopnea", "syncope", "pink frothy sputum"
        ])
        has_hypoxia = (spo2_val is not None and spo2_val < 92) or _has_any(clinical_text, [
            "cyanosis", "respiratory failure", "rr > 30", "pneumothorax"
        ])
        has_neuro_emergency = _has_any(clinical_text, [
            "altered sensorium", "focal weakness", "seizures", "neck stiffness", "meningitis", "paridagdha", "kanthakujana", "karnamula shotha"
        ])
        # PMH of IHD/CAD + chest/epigastric symptoms escalates risk immediately
        has_cad_pmh_chest = ("ihd" in history_text or "cad" in history_text or "heart disease" in history_text) and _has_any(clinical_text, ["hrid-daha", "heartburn", "epigastric", "shortness of breath", "exertional dyspnea"])

        if has_cvs_red_flag or has_hypoxia or has_cad_pmh_chest:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY,
                severity=AlertSeverity.EMERGENCY_RED,
                title="CRITICAL EMERGENCY REFERRAL: Acute Cardiopulmonary / Chest Pain Red Flag",
                description=(
                    "CVS ROS red flag (Chest Pain/Pressure, Syncope, Orthopnea), hypoxia, or high-risk CAD history with precordial distress detected."
                ),
                classical_source="Acute Cardiopulmonary Triage Protocol (Hrid-daha vs. ACS)",
                action_required="STAT 12-Lead ECG, Serial Troponin, Pulse Oximetry & Urgent Emergency Cardiology / ICU Stabilization.",
                category="emergency",
            ))

        if has_neuro_emergency:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY,
                severity=AlertSeverity.EMERGENCY_RED,
                title="CRITICAL EMERGENCY REFERRAL: Acute Neurologic / Sannipata Crisis",
                description="Altered sensorium, focal neurological deficit, seizures, or meningeal / terminal Sannipata signs detected.",
                classical_source="Neuro-Emergency & Sannipata Jwara Crisis Protocol (Ca.Chi. 3)",
                action_required="STAT Emergency Hospitalization: Capillary glucose check, Neuroimaging (CT Head), blood cultures & ICU airway support.",
                category="emergency",
            ))

        # 1F. Acute Visarpa / Sepsis & Severe Decompensated Anemia
        if "visarpa" in primary_name and getattr(top_v, "is_asadhya", False):
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY,
                severity=AlertSeverity.EMERGENCY_RED,
                title=f"CRITICAL EMERGENCY REFERRAL: {getattr(top_v, 'vyadhi_name', 'Visarpa')} (Acute Asadhya / Spreading Sepsis Risk)",
                description="Top match Visarpa presents with rapid centrifugal blistering/inflammation carrying Marma-invasion and necrotizing sepsis risk.",
                classical_source=getattr(top_v, "citation", "Charaka Chikitsa 21 / Madhava Nidana 52"),
                action_required="URGENT HOSPITAL REFERRAL: Evaluate sepsis markers, necrotizing soft-tissue spread, IV antimicrobials & hemodynamic support.",
                category="emergency",
            ))

        if hb_val is not None and hb_val < 7.0:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY,
                severity=AlertSeverity.EMERGENCY_RED,
                title=f"CRITICAL EMERGENCY REFERRAL: Severe Decompensated Pandu (Hb {hb_val:.1f} g/dL)",
                description="Critically low Hemoglobin (<7.0 g/dL) poses immediate risk of high-output cardiac failure and tissue hypoxia.",
                classical_source="Pandu Roga Decompensated Prognosis (Ca.Chi. 16)",
                action_required="URGENT HOSPITAL EVALUATION: Type & screen for packed RBC transfusion and occult bleeding evaluation.",
                category="emergency",
            ))

        # 1G. Severe Cutaneous Drug Reaction (SJS / TEN / DRESS) & Acute Bullous / Erythroderma Crisis
        is_kushtha_match = any("kushta" in n or "kushtha" in n for n in top_names)
        has_kushtha_cues = is_kushtha_match or _has_any(clinical_text, [
            "kushta", "kushtha", "skin rash", "skin patch", "hypopigmented", "plaque",
            "vesicle", "bulla", "blister", "erythroderma", "nikolsky", "ringworm",
            "dadru", "psoriasis", "leprosy", "scabies", "pama", "vicharchika", "ekakushtha"
        ])
        has_scars_red_flag = _has_any(clinical_text, [
            "nikolsky", "asboe-hansen", "stevens-johnson", "sjs", "toxic epidermal",
            "dress syndrome", "mucosal erosion", "oral erosion", "targetoid",
            "erythroderma", "90% bsa", ">90% bsa", "eczema herpeticum", "punched-out vesicle"
        ])
        has_recent_culprit_drug = _has_any(clinical_text, [
            "sulfonamide", "sulfa", "cotrimoxazole", "carbamazepine", "phenytoin",
            "lamotrigine", "allopurinol", "anticonvulsant"
        ]) and has_kushtha_cues and _has_any(clinical_text, ["fever", "blister", "erosion", "peeling", "eosinophilia"])
        has_dress_eosinophilia = (eos_val is not None and eos_val > 500.0) and has_kushtha_cues and _has_any(clinical_text, ["fever", "new drug", "nsaid", "antibiotic", "anticonvulsant", "sulfa"])

        if has_scars_red_flag or has_recent_culprit_drug or has_dress_eosinophilia:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY,
                severity=AlertSeverity.EMERGENCY_RED,
                title="CRITICAL EMERGENCY REFERRAL: SJS / TEN / DRESS / Erythroderma / Bullous Crisis",
                description=(
                    "Positive Nikolsky/Asboe-Hansen mechanics, mucosal erosions, >90% BSA Erythroderma, "
                    "Eczema Herpeticum, or drug-induced SJS/TEN/DRESS triad (new NSAID/sulfa/anticonvulsant + fever/eosinophilia) detected."
                ),
                classical_source="Kushtha Visphota/Charmadala Emergency & Modern Dermatology SJS/TEN Protocol",
                action_required="URGENT HOSPITAL / BURN-DERMATOLOGY TRIAGE: Flag all recent systemic drugs for immediate physician review, assess fluid/thermoregulation balance, CBC, LFT, RFT & Tzanck/Skin Biopsy.",
                category="emergency",
            ))

        # 1H. Leprosy (Hansen's) Acute Lepra Reaction (Type 1 / ENL) & Asthi-Majja-Shukragata Upadrava Crisis
        has_dhatugata_deformity = _has_any(clinical_text, [
            "nasa-bhanga", "saddle nose", "akshiraga", "lagophthalmos", "swaropaghata",
            "kaunya", "claw hand", "wrist drop", "foot drop", "krimi", "maggot",
            "angabheda", "auto-amputation", "plantar trophic ulcer", "trophic ulcer",
            "kakanaka", "lepra reaction", "erythema nodosum leprosum", "enl"
        ])
        has_leprosy_nerve_systemic = _lab_flag("leprosy_sss_flag") or (
            _has_any(clinical_text, ["sparsahani", "sparsajnatva", "loss of sensation", "anesthetic patch", "thickened nerve", "ulnar nerve", "great auricular"])
            and _has_any(clinical_text, ["fever", "joint pain", "neuritis", "nerve tenderness", "red eyes", "hoarse"])
        )
        if has_dhatugata_deformity or has_leprosy_nerve_systemic:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY,
                severity=AlertSeverity.EMERGENCY_RED,
                title="CRITICAL EMERGENCY REFERRAL: Hansen's Lepra Reaction (ENL) / Dhatugata Deformity Upadrava",
                description=(
                    "Asthi-Majja-Shukragata / Ch.Ni. 5/11 Upadrava red flags detected (Nasa-bhanga, Akshiraga/lagophthalmos, "
                    "Swaropaghata, Kaunya/clawing, Krimi, trophic ulcer, or acute ENL fever/neuritis / positive Slit-Skin Smear)."
                ),
                classical_source="Sushruta Nidana 5/25-26 & Charaka Nidana 5/11 (Dhatugata Kushtha / WHO Deformity Grade)",
                action_required="URGENT DERMATOLOGY / LEPROSY SPECIALIST REFERRAL: Document WHO Deformity Grade (0/1/2), Slit-Skin Smear (BI/MI), RFT (renal amyloidosis), and MANDATORY G6PD Assay before Dapsone MDT.",
                category="emergency",
            ))

        # 1I. G6PD Deficiency Safety Alert (Blocks Dapsone Hemolysis prior to Leprosy MDT Referral)
        if _lab_flag("g6pd_deficient_flag") or (g6pd_val is not None and g6pd_val < 5.5):
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY,
                severity=AlertSeverity.EMERGENCY_RED,
                title=f"CRITICAL BIOMARKER ALERT: G6PD Deficiency ({g6pd_val if g6pd_val is not None else '<5.5'} U/g Hb) — Dapsone Hemolysis Risk",
                description="G6PD enzyme activity below normal range (5.5–20.5 U/g Hb) carries high risk of severe acute hemolytic anemia if exposed to Dapsone during Leprosy MDT or Dermatitis herpetiformis workup.",
                classical_source="Mandatory Pre-MDT Hematology & Leprosy Safety Screening",
                action_required="FLAG PROMINENTLY ON REFERRAL NOTE: Contraindicates standard Dapsone; arrange specialist alternative MDT regimen & reticulocyte/bilirubin monitoring.",
                category="emergency",
            ))

        # 1K. Udara / Jalodara (Ascites) Crisis Guards: SBP / Perforation (Chhidrodara), Obstruction (Baddhagudodara), Encephalopathy / HRS
        is_udara_match = "udara" in primary_name or "jalodara" in primary_name or "ascites" in primary_name
        has_udara_cues = is_udara_match or _has_any(clinical_text, [
            "udara", "jalodara", "ascites", "shifting dullness", "fluid thrill",
            "parivritta-nabhi", "caput medusae", "baddhagudodara", "chhidrodara", "plihodara"
        ])
        has_sbp_or_perf = _lab_flag("sbp_emergency_flag") or (pmn_val is not None and pmn_val >= 250.0) or _has_any(clinical_text, [
            "chhidrodara", "gudasrava", "board-like rigidity", "rebound tenderness",
            "blumberg", "air under diaphragm", "pneumoperitoneum", "perforative peritonitis",
            "spontaneous bacterial peritonitis", "cullen's sign", "grey turner"
        ])
        has_obstruction = _has_any(clinical_text, [
            "baddhagudodara", "complete obstipation", "obstipation", "gopucchavat",
            "volvulus", "intussusception", "air-fluid levels", "tinkling bowel"
        ])
        has_he_or_hrs = _has_any(clinical_text, [
            "asterixis", "flapping tremor", "fetor hepaticus", "sleep reversal",
            "hepatic encephalopathy", "hepatorenal syndrome"
        ]) or (is_udara_match and ((na_val is not None and na_val < 130.0) or (creat_val is not None and creat_val > 1.5 and _has_any(clinical_text, ["oliguria", "mutrasanga", "cirrhosis", "ascites"]))))

        if has_sbp_or_perf:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY,
                severity=AlertSeverity.EMERGENCY_RED,
                title="CRITICAL EMERGENCY REFERRAL: Spontaneous Bacterial Peritonitis (SBP) / Chhidrodara Perforation",
                description="Ascitic PMN >= 250 cells/uL, peritoneal rebound/rigidity, Gudasrava anal discharge, or subdiaphragmatic free air detected.",
                classical_source="Ma.Ni. 35 (Chhidrodara Asadhya) & Ascitic Paracentesis SBP Protocol",
                action_required="STAT HOSPITALIZATION / SURGICAL-GI REFERRAL: Urgent Erect CXR/CT Abdomen, blood & ascitic bedside blood-culture inoculation, and immediate antimicrobial/surgical stabilization.",
                category="emergency",
            ))
        if has_obstruction:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY,
                severity=AlertSeverity.EMERGENCY_RED,
                title="CRITICAL EMERGENCY REFERRAL: Baddhagudodara / Acute Intestinal Obstruction",
                description="Complete obstipation of feces & flatus, bilious/persistent vomiting, Gopucchavat epigastric bulge, or Erect X-Ray air-fluid levels detected (Ma.Ni. 35 warns lethal >15 days).",
                classical_source="Sushruta Nidana 7 & Madhava Nidana 35 (Baddhagudodara Asadhya >15 Days)",
                action_required="URGENT SURGICAL EMERGENCY REFERRAL: NPO status, Erect Abdominal X-Ray / CT Abdomen, electrolytes & urgent surgical decompression assessment.",
                category="emergency",
            ))
        if has_he_or_hrs:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY,
                severity=AlertSeverity.EMERGENCY_RED,
                title="CRITICAL EMERGENCY REFERRAL: Hepatic Encephalopathy / Decompensated Portal HTN / Hepatorenal Crisis",
                description=(
                    f"Asterixis/sleep reversal, Hepatic Encephalopathy, or Hepatorenal/Hyponatremia markers "
                    f"({f'Na+: {na_val} mEq/L ' if na_val and na_val < 130 else ''}{f'Creatinine: {creat_val} mg/dL' if creat_val and creat_val > 1.5 else ''})."
                ),
                classical_source="Udara Upadrava (Mutrasanga) & Child-Pugh / MELD Decompensation Protocol",
                action_required="URGENT ICU / HEPATOLOGY REFERRAL: Serial neuro-monitoring, serum ammonia/electrolytes/RFT, UGI endoscopy screen if variceal risk & strict fluid/renal tracking.",
                category="emergency",
            ))

        # 1L. Mutrakrichha / Urological Crisis Guards: Urosepsis, Infected Hydronephrosis & Acute Urinary Retention / Obstructive AKI
        is_mutra_match = "mutrakrichha" in primary_name or "dysuria" in primary_name
        has_mutra_cues = is_mutra_match or _has_any(clinical_text, [
            "mutrakrichha", "dysuria", "painful micturition", "burning urination",
            "loin-to-groin", "urolithiasis", "ashmari", "pyelonephritis", "urosepsis", "mutraghata"
        ])
        has_urosepsis = _has_any(clinical_text, ["urosepsis", "infected hydronephrosis", "pyonephrosis", "wbc casts"]) or (
            has_mutra_cues
            and _has_any(clinical_text, ["high fever", "chills", "rigors", "vepathu", "38.3", "101"])
            and _has_any(clinical_text, ["hypotension", "tachycardia", "cva tenderness", "kidney punch", "hydronephrosis", "stone", "urolithiasis", "loin-to-groin", "shock"])
        )
        has_retention_aki = _has_any(clinical_text, [
            "acute urinary retention", "complete urinary retention", "mutraghata",
            "unable to pass urine", "palpable bladder", "bilateral hydronephrosis"
        ]) or (
            has_mutra_cues and ((pvr_val is not None and pvr_val > 100.0) or _has_any(clinical_text, ["hydronephrosis", "obstruction"])) and (creat_val is not None and creat_val > 1.3)
        )

        if has_urosepsis:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY,
                severity=AlertSeverity.EMERGENCY_RED,
                title="CRITICAL EMERGENCY REFERRAL: Suspected Urosepsis / Acute Pyelonephritis / Infected Hydronephrosis",
                description="High-grade fever/rigors (Vepathu) alongside dysuria/CVA tenderness/WBC casts or obstructing stone carries rapid septic shock & renal parenchymal destruction risk.",
                classical_source="Mutrakrichha Pittaja/Sannipataja Crisis & Modern Urological Emergency Protocol",
                action_required="STAT HOSPITALIZATION: Blood + Clean-catch Urine C&S BEFORE antimicrobials, CBC, Serum Creatinine/Electrolytes, Urgent USG/NCCT KUB (rule out infected obstruction).",
                category="emergency",
            ))
        if has_retention_aki:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.CRITICAL_EMERGENCY,
                severity=AlertSeverity.EMERGENCY_RED,
                title="CRITICAL EMERGENCY REFERRAL: Acute Urinary Retention (Mutraghata) / Obstructive AKI",
                description=(
                    f"Acute complete retention (Mutraghata), palpable bladder, or hydronephrosis/high PVR with rising Creatinine "
                    f"({f'PVR: {pvr_val:.0f} mL ' if pvr_val else ''}{f'Creatinine: {creat_val} mg/dL' if creat_val else ''})."
                ),
                classical_source="Sushruta Uttara 59 (Mutraghata vs. Mutrakrichha) & Obstructive Uropathy Triage",
                action_required="URGENT UROLOGY / EMERGENCY DECOMPRESSION: Bladder catheterization (if stricture Abhighataja avoid forced passage — urology suprapubic check), Electrolytes (K+ hyperkalemia), Creatinine & USG KUB.",
                category="emergency",
            ))

        # ======================================================================
        # LAYER 2: DIAGNOSTIC RULE-OUT PROMPTS FOR PREGNANCY / FEMALE
        # ======================================================================
        age_val = patient.age
        is_female = patient.gender.lower().strip() == "female"
        is_reproductive_female = is_female and (age_val is None or 12.0 <= age_val <= 52.0)

        # 2A. Rakta Gulma vs. Pregnancy / Ectopic Rule-Out (Triggered by Gulma, lump, OR GU ROS Amenorrhea/Vaginal Bleed)
        has_gulma_cue = any("gulma" in n for n in top_names) or _has_any(clinical_text, [
            "gulma", "abdominal mass", "abdominal lump", "pelvic mass", "pindita",
            "amenorrhea", "missed period", "abnormal vaginal bleed", "abdominal lump/distension"
        ])
        beta_hcg_negative = ("beta-hcg: negative" in clinical_text or "beta hcg negative" in clinical_text)
        if is_reproductive_female and has_gulma_cue and not beta_hcg_negative:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PREGNANCY_FEMALE,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title="MANDATORY RULE-OUT PROMPT: Beta-hCG & Pelvic USG (Rakta Gulma vs. Pregnancy / Ectopic)",
                description=(
                    "Reproductive-age female with abdominal/pelvic mass or GU ROS amenorrhea/bleed. Classical texts warn Rakta Gulma mimics Garbha before fetal movement."
                ),
                classical_source="Charaka Chikitsa 5 / Sushruta Uttara 42 / Madhava Nidana 28",
                action_required="Perform STAT Urine/Serum Beta-hCG & Pelvic Ultrasound BEFORE deep palpation or diagnosing Rakta Gulma. Exclude Ectopic Pregnancy first.",
                category="rule_out",
            ))

        # 2B. GDM Screening in Prameha (Pregnant or Reproductive Female)
        has_prameha_cue = (
            any("prameha" in n or "madhumeha" in n for n in top_names)
            or _lab_flag("diabetes_flag")
            or ("diabetes" in pmh_joined.lower())
            or _has_any(clinical_text, ["prameha", "madhumeha", "polyuria", "polydipsia", "nocturia", "glycosuria", "hba1c", "glucose", "urine sugar"])
        )
        if patient.is_pregnant and has_prameha_cue:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PREGNANCY_FEMALE,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title="DIAGNOSTIC RULE-OUT PROMPT: Gestational Diabetes Mellitus (GDM) Screening Protocol",
                description="Pregnancy lowers renal glucose threshold (physiological glycosuria) while causing insulin resistance — separate true GDM / DIP from benign glycosuria.",
                classical_source="Garbhini Prameha / DIPSI & IADPSG GDM Protocol",
                action_required="Order 75g 2-Hour OGTT (DIPSI/IADPSG), Fasting Plasma Glucose (GDM cutoff >=92 mg/dL), and Urine Ketones; refer Obstetrics/Endocrinology.",
                category="rule_out",
            ))
        elif is_reproductive_female and has_prameha_cue and not patient.is_pregnant:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PREGNANCY_FEMALE,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title="FEMALE DIAGNOSTIC SCREEN: Verify LMP / Rule Out Pregnancy (GDM) & Screen PCOS",
                description="In reproductive-age women with Prameha features, confirm pregnancy status (GDM screen) and evaluate PCOS-driven insulin resistance.",
                classical_source="Stri-Roga Endocrine & Prameha Differential Protocol",
                action_required="Verify LMP / Beta-hCG if uncertain before glycemic staging; assess hyperandrogenism & pelvic USG if irregular menses.",
                category="rule_out",
            ))

        # 2C. Pregnant Amlapitta & Pandu Rule-Outs
        if patient.is_pregnant and ("amlapitta" in primary_name or _has_any(clinical_text, ["heartburn", "amla udgara", "acid regurgitation", "hyperemesis"])):
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PREGNANCY_FEMALE,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title="GARBHINI DIFFERENTIAL PROMPT: Rule Out Hyperemesis Gravidarum & HELLP Syndrome",
                description="Reflux and vomiting in pregnancy can overlap with Hyperemesis Gravidarum or Pre-eclampsia / HELLP in later trimesters.",
                classical_source="Kashyapa Samhita / Obstetric GI Triage",
                action_required="Check Blood Pressure, Urine Dipstick (ketones/protein), Electrolytes, and LFT/Platelets if intractable vomiting or RUQ/epigastric pain.",
                category="rule_out",
            ))

        if patient.is_pregnant and ("pandu" in primary_name or _lab_flag("anemia_flag") or (hb_val is not None and hb_val < 11.0)):
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PREGNANCY_FEMALE,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title="GARBHINI PANDU WORKUP: Hemodilution vs. Iron Deficiency & Pre-Eclampsia Screen",
                description="Separate physiological hemodilution of pregnancy from Iron Deficiency Pandu / Thalassemia trait; screen BP if Pedal Edema is present.",
                classical_source="Charaka Sharira 8 & Chikitsa 16 (Garbhini Pandu)",
                action_required="Order CBC, Ferritin, Peripheral Smear, HPLC (if MCV low); verify BP & Urine Protein if Padashotha present.",
                category="rule_out",
            ))

        # 2D. Young Female Amavata vs. SLE Overlap
        if is_reproductive_female and "amavata" in primary_name:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PREGNANCY_FEMALE,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title="FEMALE AUTOIMMUNE RULE-OUT: Screen SLE Overlap Alongside Amavata (RA)",
                description="Symmetrical polyarthralgia with elevated inflammatory markers in reproductive-age females requires excluding SLE alongside Rheumatoid Arthritis.",
                classical_source="Amavata / Autoimmune Polyarthropathy Differential",
                action_required="Order ANA by IFA, Anti-dsDNA, Complement C3/C4, and Urinalysis alongside RF & Anti-CCP.",
                category="rule_out",
            ))

        # 2E. Pregnant Kushtha Flare (Impetigo Herpetiformis / PUPPP / ICP Rule-Out)
        if patient.is_pregnant and has_kushtha_cues:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PREGNANCY_FEMALE,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title="GARBHINI DERMATOLOGY RULE-OUT: Screen Impetigo Herpetiformis, PUPPP & Intrahepatic Cholestasis",
                description="Pregnancy-associated skin flares can mask Impetigo herpetiformis (generalized pustular psoriasis with hypocalcemia/fetal distress risk), PUPPP, or obstetric cholestasis.",
                classical_source="Pregnancy Dermatosis Triage & Kushtha Obstetric Guardrail",
                action_required="Order Serum Calcium/Albumin, LFT + Fasting Bile Acids (if severe nocturnal itching without rash), and urgent OB-Dermatology co-evaluation.",
                category="rule_out",
            ))

        # 2F. Female Udara / Ascites Rule-Out (Garbhashaya Pregnancy & Dimbagranthi Ovarian Cyst)
        if (is_female or is_reproductive_female) and has_udara_cues:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PREGNANCY_FEMALE,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title="FEMALE UDARA RULE-OUT: Exclude Garbhashaya (Pregnancy) & Dimbagranthi (Ovarian Cyst / CA-125)",
                description="Madhava Nidana 35 mandates separating Jalodara (flanks bulge outward, central resonance, widening umbilical girth) from Gravid Uterus / Garbhashaya & Ovarian Cyst (flat flanks, central dullness, unequal pubis-to-umbilicus distance).",
                classical_source="Madhava Nidana 35 (Jalodara vs. Dimbagranthi & Garbhashaya)",
                action_required="Verify Urine/Serum Beta-hCG (reproductive age), Pelvic/Abdominal USG & Serum CA-125 (<35 U/mL) prior to paracentesis.",
                category="rule_out",
            ))

        # 2G. Pregnant Mutrakrichha / Asymptomatic Bacteriuria & Pyelonephritis Alert
        if patient.is_pregnant and has_mutra_cues:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PREGNANCY_FEMALE,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title="GARBHINI MUTRAKRICHHA ALERT: High Risk of Pregnancy Pyelonephritis & Preterm Labor",
                description="Pregnancy physiologic hydroureter/stasis causes asymptomatic bacteriuria and cystitis to progress rapidly into Acute Pyelonephritis; differentiate internal UTI from external vaginitis/cervicitis.",
                classical_source="Mutrakrichha Obstetric History & Pregnancy UTI Triage",
                action_required="Collect Clean-Catch Midstream Urine R/M + Urine C&S BEFORE empiric antimicrobials, perform USG KUB (radiation-free), and coordinate Obstetric review.",
                category="rule_out",
            ))

        # ======================================================================
        # LAYER 3: AGE & PHENOTYPE DIAGNOSTIC ALERTS
        # ======================================================================
        is_lean_cues = _has_any(clinical_text, [
            "krisha", "lean", "weight loss", "unexplained weight loss", "thin",
            "emaciated", "wasting", "c-peptide", "autoantibodies", "type 1"
        ])
        is_low_cpep = _lab_flag("type1_dm_flag") or (cpep_val is not None and cpep_val < 0.2)

        if has_prameha_cue and (((age_val is not None and age_val < 30.0) and not patient.is_pregnant) or is_lean_cues or is_low_cpep):
            _add_alert(SafetyAlert(
                layer=SafetyLayer.AGE_PHENOTYPE,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title=(
                    f"TYPE 1 DM / KRISHA PRAMEHI ALERT "
                    f"({f'Age {age_val:.0f} yrs' if age_val is not None else 'Lean Phenotype'}"
                    f"{' • Weight Loss/Low C-Peptide' if (is_lean_cues or is_low_cpep) else ''})"
                ),
                description=(
                    "Charaka differentiates Sthula Pramehi (Kapha-Meda / T2DM) from Krisha Pramehi (Vataja / Type 1 DM / LADA). "
                    "Age <30 yrs, lean build / unexplained weight loss, or C-peptide <0.2 ng/mL points toward insulin deficiency with high DKA risk."
                ),
                classical_source="Charaka Chikitsa 6 / Sthula vs. Krisha Pramehi Stratification",
                action_required="Do NOT misclassify as uncomplicated Type 2 DM. Order STAT Blood/Urine Ketones, Fasting C-Peptide (<0.2 ng/mL) & GAD65/IA-2/ZnT8 autoantibodies.",
                category="rule_out",
            ))

        if age_val is not None and age_val < 16.0:
            ped_detail = "Pediatric patient (<16 yrs): reference intervals and etiologies differ markedly from adults."
            ped_action = "Apply pediatric age-specific diagnostic cutoffs."
            if "pandu" in primary_name:
                ped_detail = "Pediatric Pandu: Screen nutritional Iron Deficiency + Helminthic Pica (Mridbhakshana) vs. Congenital Hemoglobinopathies (Thalassemia/Sickle Cell)."
                ped_action = "Order Stool Ova/Cysts, Peripheral Smear, Ferritin & Hb Electrophoresis."
            elif "amavata" in primary_name:
                ped_detail = "Pediatric Joint Swelling/Fever: Rule out Juvenile Idiopathic Arthritis (JIA) & Acute Rheumatic Fever."
                ped_action = "Order ASO Titer, 12-lead ECG & Echocardiogram (Jones Criteria)."
            elif has_prameha_cue:
                ped_detail = "Pediatric Polyuria/Hyperglycemia (<16 yrs): Treat as Pediatric Type 1 Diabetes until proven otherwise — rapid DKA risk."
                ped_action = "STAT Capillary Glucose & Urine Ketones; Urgent Pediatric Endocrinology triage."

            _add_alert(SafetyAlert(
                layer=SafetyLayer.AGE_PHENOTYPE,
                severity=AlertSeverity.WARNING,
                title=f"Pediatric Diagnostic Differential Alert (Age {age_val:.0f} yrs)",
                description=ped_detail,
                classical_source="Kashyapa Samhita / Pediatric Triage Protocol",
                action_required=ped_action,
                category="rule_out",
            ))

        if age_val is not None and age_val >= 60.0:
            if "amlapitta" in primary_name:
                _add_alert(SafetyAlert(
                    layer=SafetyLayer.AGE_PHENOTYPE,
                    severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                    title="Geriatric Silent Cardiac Screen (Age >= 60 yrs)",
                    description="Elderly patients presenting with epigastric pain, nausea, or Hrid-daha frequently have atypical Acute Coronary Syndrome.",
                    classical_source="Vriddha Roga Triage Protocol",
                    action_required="Obtain 12-Lead ECG & Serum Troponin before diagnosing benign Amlapitta.",
                    category="rule_out",
                ))
            elif "gulma" in primary_name or "pandu" in primary_name:
                _add_alert(SafetyAlert(
                    layer=SafetyLayer.AGE_PHENOTYPE,
                    severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                    title="Geriatric Occult Malignancy Screen (Age >= 60 yrs)",
                    description="New-onset abdominal mass (Gulma) or unexplained microcytic Pandu in elderly patients warrants GI malignancy exclusion.",
                    classical_source="Madhava Nidana 28 / Modern GI Oncology Triage",
                    action_required="Order FIT / Stool Occult Blood, Abdominal CT & Upper/Lower GI Endoscopy.",
                    category="rule_out",
                ))

        # ======================================================================
        # LAYER 4: PMH, MEDICATION MIMICS & DOCUMENTED ALLERGIES TRIAGE
        # ======================================================================
        # 4A. Documented Allergies Alert (Suppress NKDA / No Known Drug Allergies / Negative)
        if _has_documented_allergy(patient.allergies):
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PMH_MED_ALLERGY,
                severity=AlertSeverity.WARNING,
                title=f"Documented Patient Allergy Alert: {patient.allergies}",
                description=(
                    f"Patient carries documented allergy history ('{patient.allergies}'). "
                    "Must be verified before iodinated IV contrast imaging (CT/Angiography) or emergency empirical stabilization."
                ),
                classical_source="Clinical Intake Allergy Guardrail",
                action_required="Flag allergy clearly on referral note & diagnostic imaging requisitions.",
                category="rule_out",
            ))

        # 4B. Medication-Induced Diagnostic Mimics
        if _has_any(meds_lower, ["nsaid", "ibuprofen", "diclofenac", "naproxen", "aspirin", "steroid", "prednisone"]):
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PMH_MED_ALLERGY,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title="Medication Diagnostic Mimic: Chronic NSAID / Steroid Exposure",
                description="Current NSAID/Steroid usage can independently precipitate gastritis/peptic bleed (Amlapitta/Raktapitta mimic), drug-induced hyperglycemia (Prameha), or conceal infectious fever.",
                classical_source="Adverse Drug Mimic Screen",
                action_required="Evaluate GI bleeding/ulcer risk (H. pylori/Endoscopy) and steroid-induced glycemic spike.",
                category="rule_out",
            ))

        if _has_any(meds_lower, ["warfarin", "apixaban", "rivaroxaban", "clopidogrel", "anticoagulant"]):
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PMH_MED_ALLERGY,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title="Anticoagulant / Antiplatelet Bleed Risk Alert",
                description="Patient is on anticoagulants/antiplatelets — any mucosal bleeding, melena, hematuria, or trauma carries high risk of rapid hemorrhagic decompensation.",
                classical_source="Hemorrhagic Safety Guard",
                action_required="Order STAT PT/INR, CBC & aPTT even with mild Raktapitta/bleeding symptoms.",
                category="rule_out",
            ))

        # 4C. PMH & Severity-Based Escalation
        if "chronic kidney" in history_text or "ckd" in history_text or "kidney disease" in history_text:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PMH_MED_ALLERGY,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title="PMH Renal Comorbidity Alert (CKD / Nephropathy Workup)",
                description="Documented Chronic Kidney Disease exacerbates Majjameha/Diabetic Nephropathy and Erythropoietin-deficiency Pandu.",
                classical_source="Vrikka-Meda Dushya Comorbidity Check",
                action_required="Include RFT (Serum Creatinine, eGFR, Electrolytes) & Spot Urine ACR in baseline workup; avoid nephrotoxic contrast without clearance.",
                category="rule_out",
            ))

        if patient.severity is not None and patient.severity >= 8:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PMH_MED_ALLERGY,
                severity=AlertSeverity.WARNING,
                title=f"High Symptom Severity Rating ({patient.severity}/10 — Sudden/Intense Distress)",
                description=f"Patient reported severe symptom intensity ({patient.severity}/10{f', Onset: {patient.onset}' if patient.onset else ''}). Prioritize acute ischemic, infectious, or surgical emergencies before chronic benign labeling.",
                classical_source="SOCRATES Acuity Escalation Rule",
                action_required="Confirm stable vitals (BP, HR, SpO2, Temp) immediately at bedside.",
                category="rule_out",
            ))

        # 4D. Kushtha-Specific Diagnostic Mimics & Mandatory Screening Guards
        has_topical_steroid_cue = _has_any(full_text, [
            "topical steroid", "steroid cream", "betamethasone", "clobetasol",
            "mometasone", "fluticasone", "otc cream", "tinea incognito", "panderm", "quadriderm"
        ])
        if has_kushtha_cues and has_topical_steroid_cue:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PMH_MED_ALLERGY,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title="DIAGNOSTIC MIMIC ALERT: Suspected Steroid-Modified Fungal Infection (Tinea Incognito)",
                description="Prior topical steroid/OTC cream suppresses local erythema and obscures annular Dadru borders while accelerating deep dermatophyte invasion.",
                classical_source="Kushtha Treatment & Steroid-Abuse Clerking Protocol",
                action_required="Perform 10%–20% KOH Mount + Fungal Culture (SDA) & Wood's Lamp (365 nm); halt empiric steroid cream re-use pending dermatology review.",
                category="rule_out",
            ))

        if is_kushtha_match:
            if g6pd_val is None and not _lab_flag("g6pd_deficient_flag") and (
                "mahakushta" in primary_name or "mahakushtha" in primary_name or _has_any(clinical_text, ["leprosy", "hansens", "hansen", "sparsahani", "hypopigmented", "anesthetic", "nerve"])
            ):
                _add_alert(SafetyAlert(
                    layer=SafetyLayer.PMH_MED_ALLERGY,
                    severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                    title="MANDATORY PRE-MDT SCREEN: G6PD Assay, Leprosy 6-Nerve Exam & Aupasargika Contact Screen",
                    description="Suspected Mahakushtha / Hansen's disease requires confirming sensory loss (3 Cardinal Signs) and obtaining baseline G6PD (5.5–20.5 U/g Hb), CBC, LFT, and RFT before Dapsone/MDT referral.",
                    classical_source="Sushruta Aupasargika Protocol & Pre-MDT Lab Safety Panel",
                    action_required="Complete cotton/pinprick/thermal patch check + 6-nerve palpation; order Slit-Skin Smear (BI/MI), G6PD Assay, LFT/RFT, and screen household contacts.",
                    category="rule_out",
                ))
            else:
                _add_alert(SafetyAlert(
                    layer=SafetyLayer.PMH_MED_ALLERGY,
                    severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                    title="KUSHTHA DIAGNOSTIC WORKUP: Rule Out Hansen's (Sparsahani), Occult DM (HbA1c) & Household Contagion",
                    description="All Kshudra/Mahakushtha cases require verifying preserved vs. lost sensation inside patches, excluding Diabetes Mellitus in recurrent Dadru/Shataru, and screening household contacts (Aupasargika: Pama/Dadru/Leprosy).",
                    classical_source="Sushruta Nidana 5 (Aupasargika) & Dermatology Baseline Workup",
                    action_required="Test pinprick/cotton touch in any hypopigmented patch; order KOH Mount / Skin Scraping / IgE-AEC, and FPG + HbA1c if recurrent.",
                    category="rule_out",
                ))

        # 4E. ATT Monitoring / Default MDR Screen & Immunosuppressant TB Reactivation Risk
        has_att_history = _has_any(full_text, [
            "att ", "2 hrze", "hrze", "isoniazid", "rifampicin", "pyrazinamide", "ethambutol", "anti-tubercular"
        ]) or (
            "tuberculosis" in pmh_joined.lower()
            or "prior tb" in full_text
            or (("default" in full_text or "incomplete" in full_text) and ("tb" in full_text or "att" in full_text))
        )
        if has_att_history:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PMH_MED_ALLERGY,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title="ATT SAFETY & MDR-TB WORKUP: Screen Drug Toxicity (H/R/Z/E) & Relapse / Resistance",
                description="Active/prior ATT exposure requires checking Isoniazid neuropathy, Rifampicin/Z/H hepatotoxicity (icterus/vomiting), Pyrazinamide hyperuricemia, Ethambutol optic neuritis (red-green vision), and prior default/relapse resistance.",
                classical_source="NTEP ATT OPD Monitoring & Prior TB Relapse Screen",
                action_required="Check LFT (AST/ALT/Bilirubin), Serum Uric Acid, and Red-Green Color Vision; if prior/incomplete ATT or relapse cough, order CBNAAT (GeneXpert) + MGIT Culture/DST.",
                category="rule_out",
            ))

        if _has_any(meds_lower, ["prednisone", "prednisolone", "methylprednisolone", "immunosuppressant", "methotrexate", "azathioprine", "biologic"]) and has_cough_cues:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PMH_MED_ALLERGY,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title="IMMUNOSUPPRESSION ALERT: High Risk of TB Reactivation / Miliary & Extrapulmonary TB",
                description="Chronic oral steroids or immunosuppressants blunt classic cavitation/Mantoux sensitivity and precipitate Miliary / Extrapulmonary TB reactivation.",
                classical_source="OPD Drug History & NTEP Reactivation Screen",
                action_required="Apply >=5 mm Mantoux cutoff, obtain Chest X-Ray/HRCT (tree-in-bud/miliary), CBNAAT, and examine lymph nodes/spine/serous cavities.",
                category="rule_out",
            ))

        # 4F. Udara Roga / Jalodara SAAG & Etiologic Workup Prompt
        if is_udara_match:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PMH_MED_ALLERGY,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title="UDARA / ASCITES WORKUP: Diagnostic Paracentesis (SAAG & PMN), USG Abdomen & CLD Screen",
                description="Confirm Shifting Dullness/Fluid Thrill + USG Abdomen (>=100 mL) -> Diagnostic Paracentesis: High SAAG (>=1.1 g/dL) = Portal HTN/CCF vs Low SAAG (<1.1) = TB Peritonitis (ADA >39)/Malignancy/Pancreatitis. Also quantify alcohol g/day, HBsAg/Anti-HCV & prior NSAID perforation risk.",
                classical_source="Udara Diagnostic Synthesis Protocol & Ma.Ni. 35",
                action_required="Order Diagnostic Paracentesis (SAAG, Total Protein, PMN count, ADA, Cytology), LFT/PT-INR/Platelets (<150k), RFT/Na+, HBsAg/Anti-HCV & UGI Endoscopy.",
                category="rule_out",
            ))

        # 4G. Mutrakrichha Red-Flags: >50y Painless Hematuria / PSA, Sterile Pyuria (GUTB), DRE Bacteremia & Drug Screens
        has_sterile_pyuria = _has_any(clinical_text, ["sterile pyuria"]) or (
            (pus_val is not None and pus_val > 5.0) and ("no growth" in clinical_text or "culture: negative" in clinical_text)
        )
        if has_sterile_pyuria:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PMH_MED_ALLERGY,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title="STERILE PYURIA WORKUP: Rule Out Genitourinary Tuberculosis (Urine AFB / GeneXpert CBNAAT)",
                description="Pus cells >5/HPF with negative routine bacterial Urine C&S ('sterile pyuria') is a classic clue for Sannipataja Mutrakrichha / Genitourinary TB.",
                classical_source="Mutrakrichha Microbiology & GUTB Protocol",
                action_required="Order 3 early-morning Urine AFB + Urine GeneXpert (CBNAAT), ESR/CRP & USG/CT Urography.",
                category="rule_out",
            ))

        if (age_val is not None and age_val > 50.0) and has_mutra_cues and (
            _has_any(clinical_text, ["painless gross hematuria", "painless hematuria", "gross hematuria", "sarakta"]) or (psa_val is not None and psa_val >= 4.0)
        ):
            _add_alert(SafetyAlert(
                layer=SafetyLayer.AGE_PHENOTYPE,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title=f"OLDER ADULT HEMATURIA / PSA SCREEN (Age {age_val:.0f} yrs): Exclude Urothelial Malignancy & Prostate Ca",
                description="Painless gross hematuria in >50 yrs or elevated PSA (>=4.0 ng/mL) mandates excluding Bladder Carcinoma and Prostate Carcinoma alongside BPH/stones.",
                classical_source="Mutrakrichha Sannipataja / Modern Onco-Urology Red Flag",
                action_required="Order Urine Cytology, Cystoscopy, USG KUB + PVR (<50 mL normal) & repeat Serum PSA once acute UTI settles.",
                category="rule_out",
            ))

        if is_mutra_match:
            _add_alert(SafetyAlert(
                layer=SafetyLayer.PMH_MED_ALLERGY,
                severity=AlertSeverity.DIAGNOSTIC_RULE_OUT,
                title="MUTRAKRICHHA WORKUP: Separate vs. Mutraghata, Clean-Catch C&S, NCCT/USG KUB & DRE Caution",
                description="Verify whether urine is painful/formed (Mutrakrichha) vs obstructed/retained (Mutraghata); check recent antibiotics (false-negative C&S), anticholinergics/cyclophosphamide, and avoid vigorous prostate massage in acute febrile prostatitis (bacteremia risk!).",
                classical_source="Charaka Chi. 26 / Sushruta Ut. 59 / Integrated Mutrakrichha Protocol",
                action_required="Obtain Clean-Catch Urine R/M + Urine C&S BEFORE antibiotics, USG KUB + PVR (<50 mL) / NCCT KUB (gold standard for stones), FBS/HbA1c & Urine Cytology/AFB as indicated.",
                category="rule_out",
            ))
        # ======================================================================
        # LAYER 5: RITUCHARYA & DESHA NIDANA CONTEXT (Purely Etiologic)
        # ======================================================================
        if patient.ritu:
            r_key = patient.ritu.lower().strip()
            if r_key in RITU_DIAGNOSTIC_CORRELATION:
                r_info = RITU_DIAGNOSTIC_CORRELATION[r_key]
                desha_str = f" • Desha/Location: {patient.desha}" if patient.desha else ""
                _add_alert(SafetyAlert(
                    layer=SafetyLayer.RITUCHARYA_NIDANA,
                    severity=AlertSeverity.INFO,
                    title=f"Ritucharya & Desha Context ({patient.ritu.capitalize()} Ritu{desha_str}): {r_info['dosha']}",
                    description=r_info["clinical_note"],
                    classical_source=r_info["source"],
                    action_required="Correlate current seasonal Dosha state (Chaya/Prakopa) with clinical onset.",
                    category="context",
                ))

        has_emergency_alert = len(emergency_referrals) > 0
        has_rule_out_prompts = len(rule_out_prompts) > 0
        is_safe = not has_emergency_alert

        if has_emergency_alert:
            triage_level = "CRITICAL_EMERGENCY_REFERRAL"
        elif has_rule_out_prompts:
            triage_level = "DIAGNOSTIC_RULE_OUT_REQUIRED"
        else:
            triage_level = "STANDARD_DIAGNOSTIC_WORKUP"

        return SafetyReport(
            triage_level=triage_level,
            has_emergency_alert=has_emergency_alert,
            has_rule_out_prompts=has_rule_out_prompts,
            is_safe=is_safe,
            alerts=alerts,
            emergency_referrals=emergency_referrals,
            rule_out_prompts=rule_out_prompts,
            environmental_notes=environmental_notes,
        )
