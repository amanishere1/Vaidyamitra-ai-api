"""
report_parser.py — Modern Lab Report Extractor
==============================================
Uses PyMuPDF (fitz) to extract raw text from PDF and TXT lab reports,
and parses clinical biomarkers using robust regex patterns:
  - CRP, RF, ESR (Inflammatory / Amavata / Sepsis)
  - Hemoglobin / Hb, MCV, Ferritin (Pandu / Anemia)
  - Platelets, PT / INR (Raktapitta / Hemorrhagic Triage)
  - HbA1c, Fasting/Random Glucose, Ketones, pH, HCO3, Osmolality, C-Peptide, Urine ACR (Prameha / DKA / HHS)
  - Beta-hCG (Pregnancy / Rakta Gulma & GDM Rule-Out)
  - Sputum AFB (Rajayakshma / TB), Slit-Skin Smear BI & KOH Mount (Leprosy / Dadru / Kushtha)
  - G6PD Enzyme Assay, Total IgE, Eosinophils, Tzanck/DIF, ANA & Serum Uric Acid (Dermatology & MDT Safety)
  - WBC Count (Leukocytosis / Sepsis / Visarpa)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

import pymupdf as fitz

log = logging.getLogger("report_parser")


_NUMERIC_VALUE_RE = re.compile(r"^[<>]?\s*\d+(?:\.\d+)?$")


def _is_numeric_value(val: str | None) -> bool:
    """Return True only when extracted lab value is purely numeric (optional < / > prefix)."""
    if not val:
        return False
    return bool(_NUMERIC_VALUE_RE.match(str(val).strip()))


@dataclass
class ClinicalMarker:
    name:           str
    raw_match:      str
    value:          str
    numeric_value:  float | None = None
    unit:           str = ""
    is_abnormal:    bool = False
    interpretation: str = ""

    def to_dict(self) -> dict[str, Any]:
        clean_unit = self.unit if _is_numeric_value(self.value) else ""
        return {
            "name":           self.name,
            "raw_match":      self.raw_match,
            "value":          self.value,
            "numeric_value":  self.numeric_value,
            "unit":           clean_unit,
            "is_abnormal":    self.is_abnormal,
            "interpretation": self.interpretation,
        }


@dataclass
class LabReportData:
    raw_text:           str
    markers:            list[ClinicalMarker] = field(default_factory=list)
    pregnancy_flag:     bool = False
    inflammatory_flag:  bool = False
    anemia_flag:        bool = False
    bleeding_flag:      bool = False
    infection_flag:     bool = False
    diabetes_flag:      bool = False
    dka_hhs_flag:       bool = False
    hypoglycemia_flag:       bool = False
    type1_dm_flag:           bool = False
    g6pd_deficient_flag:     bool = False
    leprosy_sss_flag:            bool = False
    allergy_eosinophilia_flag:   bool = False
    tb_positive_flag:            bool = False
    rif_resistant_tb_flag:       bool = False
    spirometry_obstructive_flag: bool = False
    sbp_emergency_flag:          bool = False
    liver_failure_flag:          bool = False
    uti_pyuria_flag:             bool = False
    psa_pvr_flag:                bool = False

    def to_summary_string(self) -> str:
        """Format markers as concise text for RAG retrieval and LLM context."""
        if not self.markers:
            return "No specific laboratory markers extracted."
        parts = []
        for m in self.markers:
            status = " [ABNORMAL]" if m.is_abnormal else ""
            unit_str = f" {m.unit}" if (_is_numeric_value(m.value) and m.unit) else ""
            parts.append(f"{m.name}: {m.value}{unit_str}{status} ({m.interpretation})")
        return "; ".join(parts)

    def to_abnormal_summary_string(self) -> str:
        """Format ONLY abnormal biomarkers cleanly without verbose parentheticals."""
        abn = [m for m in self.markers if m.is_abnormal]
        if not abn:
            return ""
        parts = []
        for m in abn:
            unit_str = f" {m.unit}" if (_is_numeric_value(m.value) and m.unit) else ""
            parts.append(f"{m.name}: {m.value}{unit_str}")
        return "; ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text":          self.raw_text[:2000],
            "markers":           [m.to_dict() for m in self.markers],
            "pregnancy_flag":    self.pregnancy_flag,
            "inflammatory_flag": self.inflammatory_flag,
            "anemia_flag":       self.anemia_flag,
            "bleeding_flag":     self.bleeding_flag,
            "infection_flag":    self.infection_flag,
            "diabetes_flag":     self.diabetes_flag,
            "dka_hhs_flag":      self.dka_hhs_flag,
            "hypoglycemia_flag":         self.hypoglycemia_flag,
            "type1_dm_flag":             self.type1_dm_flag,
            "g6pd_deficient_flag":       self.g6pd_deficient_flag,
            "leprosy_sss_flag":            self.leprosy_sss_flag,
            "allergy_eosinophilia_flag":   self.allergy_eosinophilia_flag,
            "tb_positive_flag":            self.tb_positive_flag,
            "rif_resistant_tb_flag":       self.rif_resistant_tb_flag,
            "spirometry_obstructive_flag": self.spirometry_obstructive_flag,
            "sbp_emergency_flag":          self.sbp_emergency_flag,
            "liver_failure_flag":          self.liver_failure_flag,
            "uti_pyuria_flag":             self.uti_pyuria_flag,
            "psa_pvr_flag":                self.psa_pvr_flag,
            "summary":                     self.to_summary_string(),
        }


# ── Regex Patterns & Diagnostic Rules ─────────────────────────────────────────

MARKER_PATTERNS: list[dict[str, Any]] = [
    # 1. CRP
    {
        "name": "CRP (C-Reactive Protein)",
        "pattern": re.compile(
            r"(?:crp|\bc[- ]?reactive\s+protein)(?:\s*\([^)]*\))?[\s:]+(?:quant(?:itative)?[\s:]*)?(?:(?:high|elevated|positive)|([><]?\s*\d+(?:\.\d+)?))\s*(mg\s*/\s*[dl|l]|iu\s*/\s*ml)?",
            re.IGNORECASE,
        ),
        "qualitative_pattern": re.compile(
            r"(?:crp|\bc[- ]?reactive\s+protein)(?:\s*\([^)]*\))?[\s:]+(positive|reactive|elevated|high)",
            re.IGNORECASE,
        ),
        "unit": "mg/L",
        "threshold_high": 6.0,
        "interp_high": "Elevated acute systemic inflammation (Ama / Pitta-Rakta involvement)",
        "interp_normal": "Normal systemic inflammatory baseline",
        "flag_attr": "inflammatory_flag",
    },
    # 2. RF (Rheumatoid Factor)
    {
        "name": "RF (Rheumatoid Factor)",
        "pattern": re.compile(
            r"(?:rf|\brheumatoid\s+factor|\bra\s+factor)(?:\s*\([^)]*\))?[\s:]+(?:quant(?:itative)?[\s:]*)?(?:(?:positive|reactive|high)|([><]?\s*\d+(?:\.\d+)?))\s*(iu\s*/\s*ml|u\s*/\s*ml)?",
            re.IGNORECASE,
        ),
        "qualitative_pattern": re.compile(
            r"(?:rf|\brheumatoid\s+factor|\bra\s+factor)(?:\s*\([^)]*\))?[\s:]+(positive|reactive|high)",
            re.IGNORECASE,
        ),
        "unit": "IU/mL",
        "threshold_high": 14.0,
        "interp_high": "Seropositive Rheumatoid Factor (strong correlation with Amavata)",
        "interp_normal": "Negative / Seronegative RF",
        "flag_attr": "inflammatory_flag",
    },
    # 3. ESR
    {
        "name": "ESR (Erythrocyte Sedimentation Rate)",
        "pattern": re.compile(
            r"(?:esr|\berythrocyte\s+sedimentation\s+rate|westergren)(?:\s*\([^)]*\))?[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(mm\s*/\s*(?:1st\s*)?hr)?",
            re.IGNORECASE,
        ),
        "unit": "mm/hr",
        "threshold_high": 20.0,
        "interp_high": "Elevated ESR indicating ongoing chronic/subacute inflammatory response",
        "interp_normal": "Normal erythrocyte sedimentation rate",
        "flag_attr": "inflammatory_flag",
    },
    # 4. Hemoglobin (Hb)
    {
        "name": "Hemoglobin (Hb)",
        "pattern": re.compile(
            r"(?:hemoglobin|haemoglobin|\bhb)(?:\s*\([^)]*\))?[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(g\s*/\s*dl|gm\s*/\s*dl|gm\s*%)?",
            re.IGNORECASE,
        ),
        "unit": "g/dL",
        "threshold_low": 12.0,
        "interp_low": "Decreased Hemoglobin indicative of Pandu (Anemia); <7 g/dL signals severe decompensation",
        "interp_normal": "Normal Hemoglobin concentration",
        "flag_attr": "anemia_flag",
    },
    # 5. MCV
    {
        "name": "MCV (Mean Corpuscular Volume)",
        "pattern": re.compile(
            r"(?:mean\s+corpuscular\s+volume|mcv)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(fl|cu\s*mm)?",
            re.IGNORECASE,
        ),
        "unit": "fL",
        "threshold_low": 80.0,
        "threshold_high": 100.0,
        "interp_low": "Microcytic red cells (Iron deficiency / Thalassemia screen in Pandu)",
        "interp_high": "Macrocytic red cells (Vitamin B12/Folate deficiency Pandu)",
        "interp_normal": "Normocytic red cell volume",
        "flag_attr": "anemia_flag",
    },
    # 6. Ferritin
    {
        "name": "Serum Ferritin",
        "pattern": re.compile(
            r"(?:serum\s+ferritin|ferritin)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(ng\s*/\s*ml|mcg\s*/\s*l)?",
            re.IGNORECASE,
        ),
        "unit": "ng/mL",
        "threshold_low": 30.0,
        "interp_low": "Depleted iron stores confirming Iron Deficiency Pandu",
        "interp_normal": "Adequate iron stores",
        "flag_attr": "anemia_flag",
    },
    # 7. Platelets
    {
        "name": "Platelet Count",
        "pattern": re.compile(
            r"(?:platelet\s+count|platelets|plt)[\s:]+([><]?\s*\d+(?:[\.,]\d+)?)\s*(lakhs?|k\s*/\s*ul|/\s*cumm|/\s*mc?l|\*10\^3\s*/\s*ul)?",
            re.IGNORECASE,
        ),
        "unit": "cells/mcL",
        "threshold_low": 150000.0,
        "interp_low": "Thrombocytopenia (Raktapitta bleeding / hemorrhagic triage risk)",
        "interp_normal": "Normal platelet count",
        "flag_attr": "bleeding_flag",
    },
    # 8. PT / INR
    {
        "name": "PT / INR",
        "pattern": re.compile(
            r"(?:prothrombin\s+time|pt\s*[-/]?\s*inr|inr)[\s:]+([><]?\s*\d+(?:\.\d+)?)",
            re.IGNORECASE,
        ),
        "unit": "ratio",
        "threshold_high": 1.2,
        "interp_high": "Prolonged coagulation time (Coagulopathy / Asadhya Raktapitta triage flag)",
        "interp_normal": "Normal coagulation ratio",
        "flag_attr": "bleeding_flag",
    },
    # 9. HbA1c
    {
        "name": "HbA1c (Glycated Hemoglobin)",
        "pattern": re.compile(
            r"(?:hba1c|glycated\s+hemoglobin|glycosylated\s+hemoglobin)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*%?",
            re.IGNORECASE,
        ),
        "unit": "%",
        "threshold_high": 6.4,
        "interp_high": "Elevated HbA1c (>=6.5% Diagnostic for Prameha / Diabetes Mellitus; 5.7-6.4% Prediabetes)",
        "interp_normal": "Normal glycemic control (<5.7%)",
        "flag_attr": "diabetes_flag",
    },
    # 10. Fasting Blood Glucose (FPG/FBS)
    {
        "name": "Fasting Blood Glucose (FPG)",
        "pattern": re.compile(
            r"(?:fasting\s+(?:plasma|blood)\s+(?:glucose|sugar)|(?:blood\s+glucose\s*\(fasting\))|\bfpg\b|\bfbs\b)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(mg\s*/\s*dl|mmol\s*/\s*l)?",
            re.IGNORECASE,
        ),
        "unit": "mg/dL",
        "threshold_high": 125.9,
        "threshold_low": 54.0,
        "interp_high": "Elevated Fasting Glucose (>=126 mg/dL diagnostic of Prameha / DM)",
        "interp_low": "Severe Hypoglycemia (<54 mg/dL — neuroglycopenic emergency risk)",
        "flag_attr": "diabetes_flag",
    },
    # 11. Random / Post-Prandial Blood Glucose (RBS/PPBS)
    {
        "name": "Blood Glucose (Random/PPBS)",
        "pattern": re.compile(
            r"(?:random\s+(?:plasma|blood)\s+(?:glucose|sugar)|post\s*prandial\s+(?:blood\s+)?(?:glucose|sugar)|\brbs\b|\bppbs\b|\b2[- ]?hr\s+ogtt\b)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(mg\s*/\s*dl|mmol\s*/\s*l)?",
            re.IGNORECASE,
        ),
        "unit": "mg/dL",
        "threshold_high": 199.9,
        "threshold_low": 54.0,
        "interp_high": "Marked Hyperglycemia (>=200 mg/dL Prameha/DM; >=250 screen DKA ketones; >=600 HHS crisis)",
        "interp_low": "Severe Hypoglycemia (<54 mg/dL — altered sensorium emergency risk)",
        "flag_attr": "diabetes_flag",
    },
    # 12. Blood / Urine Ketones (DKA Marker)
    {
        "name": "Blood / Urine Ketones",
        "pattern": re.compile(
            r"(?:(?:blood|serum|urine)\s+ketones?|beta[- ]?hydroxybutyrate|ketone\s+bodies)[\s:]+(?:(?:positive|large|moderate|high|[+]{2,4})|([><]?\s*\d+(?:\.\d+)?))\s*(mmol\s*/\s*l|mg\s*/\s*dl)?",
            re.IGNORECASE,
        ),
        "qualitative_pattern": re.compile(
            r"(?:(?:blood|serum|urine)\s+ketones?|ketone\s+bodies)[\s:]+(positive|large|moderate|high|present|[+]{2,4})",
            re.IGNORECASE,
        ),
        "unit": "mmol/L",
        "threshold_high": 2.99,
        "interp_high": "CRITICAL KETONEMIA/KETONURIA: Screen immediately for Diabetic Ketoacidosis (DKA Crisis)",
        "interp_normal": "Negative / Non-ketotic state",
        "flag_attr": "dka_hhs_flag",
    },
    # 13. Serum Bicarbonate (HCO3) & Arterial pH
    {
        "name": "Serum Bicarbonate (HCO3)",
        "pattern": re.compile(
            r"(?:bicarbonate|\bhco3\b)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(meq\s*/\s*l|mmol\s*/\s*l)?",
            re.IGNORECASE,
        ),
        "unit": "mEq/L",
        "threshold_low": 18.0,
        "interp_low": "Metabolic Acidosis (HCO3 < 18 mEq/L — CRITICAL DKA / Sepsis red-flag marker)",
        "interp_normal": "Normal serum bicarbonate reserve",
        "flag_attr": "dka_hhs_flag",
    },
    {
        "name": "Arterial pH",
        "pattern": re.compile(
            r"(?:arterial\s+ph|venous\s+ph|\bph\b)[\s:]+([><]?\s*\d+(?:\.\d+)?)",
            re.IGNORECASE,
        ),
        "unit": "pH",
        "threshold_low": 7.30,
        "threshold_high": 7.48,
        "interp_low": "Acidemia (pH < 7.30 — CRITICAL DKA / Systemic Acidosis Emergency)",
        "interp_high": "Alkalemia (pH > 7.48)",
        "interp_normal": "Normal acid-base balance",
        "flag_attr": "dka_hhs_flag",
    },
    # 14. Serum Osmolality (HHS Marker)
    {
        "name": "Serum Osmolality",
        "pattern": re.compile(
            r"(?:serum\s+osmolality|effective\s+osmolality|osmolality)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(mosm\s*/\s*kg)?",
            re.IGNORECASE,
        ),
        "unit": "mOsm/kg",
        "threshold_high": 320.0,
        "interp_high": "CRITICAL HYPEROSMOLALITY (>320 mOsm/kg — Hyperosmolar Hyperglycemic State / HHS Crisis)",
        "interp_normal": "Normal serum osmolality",
        "flag_attr": "dka_hhs_flag",
    },
    # 15. Fasting C-Peptide & DM Autoantibodies (Type 1 DM / Krisha Pramehi)
    {
        "name": "Fasting C-Peptide",
        "pattern": re.compile(
            r"(?:fasting\s+c[- ]?peptide|\bc[- ]?peptide)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(ng\s*/\s*ml|nmol\s*/\s*l)?",
            re.IGNORECASE,
        ),
        "unit": "ng/mL",
        "threshold_low": 0.2,
        "interp_low": "Markedly depleted beta-cell reserve (<0.2 ng/mL — Type 1 DM / Krisha Pramehi phenotype)",
        "interp_normal": "Preserved endogenous insulin / C-peptide secretion",
        "flag_attr": "type1_dm_flag",
    },
    {
        "name": "Spot Urine ACR (Microalbumin)",
        "pattern": re.compile(
            r"(?:urine\s+acr|spot\s+acr|albumin[- ]to[- ]creatinine\s+ratio|microalbumin)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(mg\s*/\s*g|mg\s*/\s*l)?",
            re.IGNORECASE,
        ),
        "unit": "mg/g",
        "threshold_high": 30.0,
        "interp_high": "Albuminuria (>=30 mg/g — Early Diabetic Nephropathy / Vrikka-Meda Dushya involvement)",
        "interp_normal": "Normal urine albumin excretion",
        "flag_attr": "diabetes_flag",
    },
    # 16. WBC Count (Leukocytosis / Visarpa / Sepsis)
    {
        "name": "WBC Count",
        "pattern": re.compile(
            r"(?:wbc\s+count|total\s+leukocyte\s+count|\btlc\b)[\s:]+([><]?\s*\d+(?:[\.,]\d+)?)\s*(cells\s*/\s*cumm|/\s*cumm|/\s*mc?l)?",
            re.IGNORECASE,
        ),
        "unit": "cells/cumm",
        "threshold_high": 11000.0,
        "threshold_low": 4000.0,
        "interp_high": "Leukocytosis indicating acute infectious / inflammatory response (Jwara / Visarpa / Sepsis screen)",
        "interp_low": "Leukopenia (Viral / Marrow suppression / Pancytopenia screen)",
        "interp_normal": "Normal leukocyte count",
        "flag_attr": "infection_flag",
    },
    # 17. Beta-hCG
    {
        "name": "Beta-hCG",
        "pattern": re.compile(
            r"(?:beta\s*[-]?\s*hcg|b[-]?hcg|human\s+chorionic\s+gonadotropin)[\s:]+(?:(?:positive|detected)|([><]?\s*\d+(?:\.\d+)?))\s*(miu\s*/\s*ml|iu\s*/\s*l)?",
            re.IGNORECASE,
        ),
        "qualitative_pattern": re.compile(
            r"(?:beta\s*[-]?\s*hcg|b[-]?hcg|urine\s+pregnancy\s+test|upt)[\s:]+(positive|detected|reactive)",
            re.IGNORECASE,
        ),
        "unit": "mIU/mL",
        "threshold_high": 25.0,
        "interp_high": "Positive Beta-hCG confirming Pregnancy (Garbhini); triggers GDM & Garbhini triage guards",
        "interp_normal": "Negative Beta-hCG",
        "flag_attr": "pregnancy_flag",
    },
    # 18. Sputum AFB (ZN Stain / LED-FM)
    {
        "name": "Sputum AFB",
        "pattern": re.compile(
            r"(?:sputum\s+(?:for\s+)?afb|sputum\s+(?:afb\s+)?(?:smear|stain|microscopy)|zn\s+stain|led[- ]?fm)[\s:]+([1234]\+?|positive|seen|detected|negative|not\s+seen)",
            re.IGNORECASE,
        ),
        "unit": "stain",
        "is_qualitative": True,
        "interp_positive": "Acid Fast Bacilli detected confirming Rajayakshma / Pulmonary Tuberculosis (Infectious Emergency)",
        "interp_normal": "AFB negative",
        "flag_attr": "tb_positive_flag",
    },
    # 18b. CBNAAT / GeneXpert MTB-RIF / TrueNat (1st-line NTEP Test)
    {
        "name": "CBNAAT / GeneXpert MTB/RIF",
        "pattern": re.compile(
            r"(?:cbnaat(?:\s*/\s*genexpert(?:\s+mtb\s*/?\s*rif)?)?|genexpert(?:\s+mtb\s*/?\s*rif)?|xpert\s*mtb(?:\s*/?\s*rif)?|truenat)\s*[:=]\s*([^\r\n;]+)",
            re.IGNORECASE,
        ),
        "unit": "molecular",
        "is_qualitative": True,
        "interp_positive": "MTB Detected on CBNAAT/GeneXpert (1st-line NTEP) — Confirm Rifampicin susceptibility & urgent NTEP respiratory isolation/referral",
        "interp_normal": "MTB NOT detected on CBNAAT/GeneXpert",
        "flag_attr": "tb_positive_flag",
    },
    # 18c. Pleural / Ascitic Fluid ADA (Tuberculous Effusion / TB Peritonitis)
    {
        "name": "Pleural / Ascitic Fluid ADA",
        "pattern": re.compile(
            r"(?:(?:pleural|ascitic)(?:\s+fluid)?\s+ada|adenosine\s+deaminase)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(u\s*/\s*l|iu\s*/\s*l)?",
            re.IGNORECASE,
        ),
        "unit": "U/L",
        "threshold_high": 39.0,
        "interp_high": "Elevated Fluid ADA (>39–40 U/L — strongly indicates Tuberculous Peritonitis Kaphodara / TB Pleural Effusion)",
        "interp_normal": "Fluid ADA <= 39 U/L",
        "flag_attr": "tb_positive_flag",
    },
    # 18d. Mantoux / TST
    {
        "name": "Mantoux (TST)",
        "pattern": re.compile(
            r"(?:mantoux(?:\s+test)?|\btst\b|tuberculin\s+skin\s+test)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(mm)",
            re.IGNORECASE,
        ),
        "unit": "mm",
        "threshold_high": 9.9,
        "interp_high": "Positive Mantoux (>=10 mm; >=5 mm in HIV/immunosuppressed — indicates TB sensitization/latent infection; confirm active TB via Sputum CBNAAT/CXR)",
        "interp_normal": "Mantoux negative (<10 mm)",
        "flag_attr": "infection_flag",
    },
    # 18e. Spirometry FEV1/FVC Ratio (Asthma vs COPD / Chronic Bronchitis)
    {
        "name": "Spirometry FEV1/FVC",
        "pattern": re.compile(
            r"(?:fev1\s*/\s*fvc(?:\s+ratio)?)[\s:]+([><]?\s*(?:0\.\d+|\d{2}(?:\.\d+)?))\s*(%)?",
            re.IGNORECASE,
        ),
        "unit": "ratio",
        "threshold_low": 0.70,
        "interp_low": "Obstructive Airway Pattern (FEV1/FVC < 0.70 — assess >=12% & 200 mL bronchodilator reversibility for Asthma vs COPD/Chronic Bronchitis)",
        "interp_normal": "Normal FEV1/FVC ratio",
        "flag_attr": "spirometry_obstructive_flag",
    },
    # 19. KOH Mount (Dadru / Sidhma)
    {
        "name": "KOH Mount",
        "pattern": re.compile(
            r"(?:koh\s+mount|skin\s+scraping\s+(?:for\s+)?koh)[\s:]+(positive|seen|fungal\s+hyphae\s+seen|branching\s+septate\s+hyphae|spaghetti\s+and\s+meatballs|spores\s+seen|negative|no\s+hyphae)",
            re.IGNORECASE,
        ),
        "unit": "microscopy",
        "is_qualitative": True,
        "interp_positive": "Fungal hyphae/spores seen confirming Dadru / Sidhma / Kshudra Kushtha (Dermatophytosis / P. versicolor)",
        "interp_normal": "KOH negative (no hyphae)",
        "flag_attr": "infection_flag",
    },
    # 20. Slit-Skin Smear (SSS / Bacteriological Index BI — Leprosy / Mahakushtha)
    {
        "name": "Slit-Skin Smear (SSS)",
        "pattern": re.compile(
            r"(?:slit[- ]?skin\s+smear|\bsss\b|bacteriological\s+index|\bleprosy\s+bi\b)[\s:]+([1-6]\+|positive|afb\s+(?:seen|positive)|bacilli\s+seen|multibacillary|negative|0)",
            re.IGNORECASE,
        ),
        "unit": "BI",
        "is_qualitative": True,
        "interp_positive": "Positive Slit-Skin Smear (BI 1+ to 6+ AFB) — Confirms Multibacillary Leprosy (Cardinal Sign #3); MANDATORY G6PD Assay before Dapsone MDT!",
        "interp_normal": "Slit-Skin Smear negative (BI = 0)",
        "flag_attr": "leprosy_sss_flag",
    },
    # 21. G6PD Enzyme Assay (Mandatory before Dapsone MDT)
    {
        "name": "G6PD Enzyme Assay",
        "pattern": re.compile(
            r"(?:g6pd(?:\s+enzyme)?(?:\s+assay)?)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(u\s*/\s*g\s*hb|u/g)?",
            re.IGNORECASE,
        ),
        "qualitative_pattern": re.compile(
            r"(?:g6pd(?:\s+enzyme)?(?:\s+assay)?)[\s:]+(deficient|low|abnormal|reactive)",
            re.IGNORECASE,
        ),
        "unit": "U/g Hb",
        "threshold_low": 5.5,
        "interp_high": "CRITICAL G6PD DEFICIENCY (<5.5 U/g Hb): High risk of acute hemolytic anemia — AVOID Dapsone & oxidative drugs during Leprosy MDT!",
        "interp_low": "CRITICAL G6PD DEFICIENCY (<5.5 U/g Hb): High risk of acute hemolytic anemia — AVOID Dapsone in Leprosy MDT!",
        "interp_normal": "Normal G6PD activity (5.5–20.5 U/g Hb)",
        "flag_attr": "g6pd_deficient_flag",
    },
    # 22. Absolute Eosinophil Count / Eosinophils (Atopy / Scabies / DRESS)
    {
        "name": "Absolute Eosinophil Count (AEC)",
        "pattern": re.compile(
            r"(?:absolute\s+eosinophil\s+count|\baec\b|eosinophils?)[\s:]+([><]?\s*\d+(?:[.,]\d+)?)\s*(/\s*[muµ]?l|cells\s*/\s*cumm|/\s*cumm)?",
            re.IGNORECASE,
        ),
        "unit": "/uL",
        "threshold_high": 500.0,
        "interp_high": "Eosinophilia (>500/uL — supports Atopic Eczema / Vicharchika, Scabies / Pama, or Drug Reaction / DRESS emergency)",
        "interp_normal": "Normal eosinophil count (<500/uL)",
        "flag_attr": "allergy_eosinophilia_flag",
    },
    # 23. Total Serum IgE (Atopic Dermatitis / Urticaria)
    {
        "name": "Total Serum IgE",
        "pattern": re.compile(
            r"(?:total\s+(?:serum\s+)?ige|\bserum\s+ige\b)[\s:]+([><]?\s*\d+(?:[.,]\d+)?)\s*(iu\s*/\s*ml|ku/l)?",
            re.IGNORECASE,
        ),
        "unit": "IU/mL",
        "threshold_high": 150.0,
        "interp_high": "Elevated Serum IgE (>150 IU/mL — supports Atopic Dermatitis / Vicharchika or Urticaria)",
        "interp_normal": "Normal total serum IgE (<150 IU/mL)",
        "flag_attr": "allergy_eosinophilia_flag",
    },
    # 24. Tzanck Smear / DIF (Herpes vs Pemphigus / Bullous Pemphigoid)
    {
        "name": "Tzanck Smear / DIF",
        "pattern": re.compile(
            r"(?:tzanck\s+smear|direct\s+immunofluorescence|\bdif\b)[\s:]+(positive|multinucleated\s+giant\s+cells|acantholytic\s+cells|fish[- ]?net\s+igg|linear\s+igg|negative)",
            re.IGNORECASE,
        ),
        "unit": "pathology",
        "is_qualitative": True,
        "interp_positive": "Positive Tzanck/DIF finding (Multinucleated giant cells = Herpes/Eczema Herpeticum; Acantholytic/Fish-net IgG = Pemphigus crisis)",
        "interp_normal": "Negative / unremarkable Tzanck or DIF",
        "flag_attr": "infection_flag",
    },
    # 25. ANA & Serum Uric Acid (Autoimmune DLE / Severe Psoriasis)
    {
        "name": "ANA (Antinuclear Antibody)",
        "pattern": re.compile(
            r"(?:\bana\b|antinuclear\s+antibody)[\s:]+(positive|reactive|homogeneous|speckled|1:(?:80|160|320|640|1280)|negative)",
            re.IGNORECASE,
        ),
        "unit": "titer",
        "is_qualitative": True,
        "interp_positive": "Positive ANA (>=1:80 — screen SLE / Discoid Lupus / Rishyajihva Kushtha or Amavata overlap)",
        "interp_normal": "ANA negative (<1:40)",
        "flag_attr": "inflammatory_flag",
    },
    {
        "name": "Serum Uric Acid",
        "pattern": re.compile(
            r"(?:serum\s+uric\s+acid|\buric\s+acid\b)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(mg\s*/\s*dl)?",
            re.IGNORECASE,
        ),
        "unit": "mg/dL",
        "threshold_high": 7.2,
        "interp_high": "Hyperuricemia (>7.2 mg/dL — rapid keratinocyte turnover in severe Psoriasis / Mandala / Ekakushtha)",
        "interp_normal": "Normal serum uric acid (3.5–7.2 mg/dL)",
        "flag_attr": "inflammatory_flag",
    },
    # 26. Udara / Ascites SAAG (Serum-Ascites Albumin Gradient)
    {
        "name": "SAAG (Ascitic Gradient)",
        "pattern": re.compile(
            r"(?:\bsaag\b|serum[- ]?ascites\s+albumin\s+gradient)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(g\s*/\s*dl)?",
            re.IGNORECASE,
        ),
        "unit": "g/dL",
        "threshold_high": 1.09,
        "interp_high": "High SAAG (>=1.1 g/dL — Portal Hypertension: Cirrhosis, Alcoholic Hepatitis, CCF, Budd-Chiari)",
        "interp_normal": "Low SAAG (<1.1 g/dL — Non-Portal HTN Peritoneal Disease: screen ADA for TB, Cytology for Malignancy, Amylase for Pancreatitis)",
        "flag_attr": "liver_failure_flag",
    },
    # 27. Ascitic PMN / Neutrophil Count (SBP Critical Alert)
    {
        "name": "Ascitic PMN Count",
        "pattern": re.compile(
            r"(?:ascitic\s+(?:fluid\s+)?(?:pmn|neutrophils?)(?:\s+count)?|\bpmns?(?:\s+count)?)[\s:]+([><]?\s*\d+(?:[.,]\d+)?)\s*(cells\s*/\s*[muµ]?l|/\s*[muµ]?l|/\s*cumm)?",
            re.IGNORECASE,
        ),
        "unit": "cells/uL",
        "threshold_high": 249.0,
        "interp_high": "CRITICAL SPONTANEOUS BACTERIAL PERITONITIS (PMN >= 250 cells/uL): Immediate Ascitic Culture & Emergency Hospitalization!",
        "interp_normal": "Ascitic PMN < 250 cells/uL (No SBP)",
        "flag_attr": "sbp_emergency_flag",
    },
    # 28. Serum Albumin (CLD / Nephrotic / Udara)
    {
        "name": "Serum Albumin",
        "pattern": re.compile(
            r"(?:serum\s+albumin|\bs\.?\s*albumin\b)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(g\s*/\s*dl)?",
            re.IGNORECASE,
        ),
        "unit": "g/dL",
        "threshold_low": 3.0,
        "interp_low": "Hypoalbuminemia (<3.0 g/dL — impaired hepatic synthesis CLD / Nephrotic syndrome / Jalodara)",
        "interp_normal": "Normal serum albumin (3.5–5.0 g/dL)",
        "flag_attr": "liver_failure_flag",
    },
    # 29. Serum Bilirubin, AST/ALT, Sodium & Creatinine (Udara / Pittodara / HRS)
    {
        "name": "Serum Bilirubin",
        "pattern": re.compile(
            r"(?:(?:total|serum)\s+bilirubin|\bbilirubin\b)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(mg\s*/\s*dl)?",
            re.IGNORECASE,
        ),
        "unit": "mg/dL",
        "threshold_high": 1.2,
        "interp_high": "Hyperbilirubinemia (>1.2 mg/dL — Pittodara / Acute Hepatitis / Cholestasis / Decompensated CLD)",
        "interp_normal": "Normal serum bilirubin (0.1–1.2 mg/dL)",
        "flag_attr": "liver_failure_flag",
    },
    {
        "name": "Serum Sodium (Na+)",
        "pattern": re.compile(
            r"(?:serum\s+sodium|\bsodium\b|\bna\+?\b)[\s:]+([><]?\s*\d{2,3}(?:\.\d+)?)\s*(meq\s*/\s*l|mmol\s*/\s*l)?",
            re.IGNORECASE,
        ),
        "unit": "mEq/L",
        "threshold_low": 130.0,
        "threshold_high": 145.0,
        "interp_high": "Hypernatremia (>145 mEq/L)",
        "interp_low": "Hyponatremia (<130 mEq/L — predicts poor prognosis in Ascites / Jalodara / Hepatorenal risk)",
        "interp_normal": "Normal serum sodium (135–145 mEq/L)",
        "flag_attr": "liver_failure_flag",
    },
    {
        "name": "Serum Creatinine",
        "pattern": re.compile(
            r"(?:serum\s+creatinine|\bs\.?\s*creatinine\b|\bcreatinine\b)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(mg\s*/\s*dl)?",
            re.IGNORECASE,
        ),
        "unit": "mg/dL",
        "threshold_high": 1.3,
        "interp_high": "Elevated Serum Creatinine (>1.3 mg/dL — renal dysfunction / AKI / obstructive uropathy)",
        "interp_normal": "Normal serum creatinine (0.7–1.3 mg/dL)",
        "flag_attr": "liver_failure_flag",
    },
    # 30. Mutrakrichha / Urology Panel (Urine R/M, C&S, PSA, PVR, Serum Calcium)
    {
        "name": "Urine Pus Cells (WBCs)",
        "pattern": re.compile(
            r"(?:urine\s+)?(?:pus\s+cells|urine\s+wbcs?)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(/\s*hpf)?",
            re.IGNORECASE,
        ),
        "unit": "/HPF",
        "threshold_high": 5.0,
        "interp_high": "Pyuria (>5 Pus Cells/HPF — active UTI, pyelonephritis, stone irritation, or Genitourinary TB if sterile pyuria)",
        "interp_normal": "Normal urine pus cells (0–5 /HPF)",
        "flag_attr": "uti_pyuria_flag",
    },
    {
        "name": "Urine Nitrites / Leukocyte Esterase",
        "pattern": re.compile(
            r"(?:urine\s+)?(?:nitrites?|leukocyte\s+esterase)[\s:]+(positive|reactive|trace|detected|present|negative)",
            re.IGNORECASE,
        ),
        "unit": "dipstick",
        "is_qualitative": True,
        "interp_positive": "Positive Urine Nitrites / Leukocyte Esterase — bacterial UTI / pyuria (Pittaja Mutrakrichha; confirm Urine C&S)",
        "interp_normal": "Urine Nitrites / Leukocyte Esterase negative",
        "flag_attr": "uti_pyuria_flag",
    },
    {
        "name": "Urine Culture & Sensitivity",
        "pattern": re.compile(
            r"(?:urine\s+culture(?:\s*&?\s*sensitivity)?|\burine\s+c&s\b)[\s:]+([^\r\n;]+)",
            re.IGNORECASE,
        ),
        "unit": "CFU/mL",
        "is_qualitative": True,
        "interp_positive": "Significant Bacteriuria on Urine Culture — bacterial UTI confirmed (check susceptibility)",
        "interp_normal": "No growth / Sterile Urine Culture (<10^3 CFU/mL — if pyuria present, mandatory Urine AFB/GeneXpert CBNAAT for GUTB!)",
        "flag_attr": "uti_pyuria_flag",
    },
    {
        "name": "Urine RBCs",
        "pattern": re.compile(
            r"(?:urine\s+rbcs?|microscopic\s+hematuria\s+rbcs?)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(/\s*hpf)?",
            re.IGNORECASE,
        ),
        "unit": "/HPF",
        "threshold_high": 3.0,
        "interp_high": "Microscopic Hematuria (>3 RBCs/HPF — screen Ashmari/Urolithiasis, hemorrhagic cystitis, GN, or >50y Urothelial Ca)",
        "interp_normal": "Normal urine RBCs (0–2 /HPF)",
        "flag_attr": "bleeding_flag",
    },
    {
        "name": "Serum PSA",
        "pattern": re.compile(
            r"(?:serum\s+psa|\bpsa\b)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(ng\s*/\s*ml)?",
            re.IGNORECASE,
        ),
        "unit": "ng/mL",
        "threshold_high": 4.0,
        "interp_high": "Elevated Serum PSA (>=4.0 ng/mL — BPH, Acute Prostatitis, or Prostate Carcinoma screen in males >50 yrs)",
        "interp_normal": "Normal serum PSA (<4.0 ng/mL)",
        "flag_attr": "psa_pvr_flag",
    },
    {
        "name": "Post-Void Residual (PVR)",
        "pattern": re.compile(
            r"(?:post[- ]?void\s+residual(?:\s+urine)?|\bpvr\b)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*(ml)?",
            re.IGNORECASE,
        ),
        "unit": "mL",
        "threshold_high": 100.0,
        "interp_high": "Elevated Post-Void Residual PVR (>100 mL — significant bladder outlet obstruction / BPH / stricture -> Mutraghata risk)",
        "interp_normal": "Normal PVR (<50–100 mL)",
        "flag_attr": "psa_pvr_flag",
    },
]


# ── Extraction Logic ──────────────────────────────────────────────────────────

def extract_text_from_file(file_content: bytes, filename: str = "") -> str:
    """Extract plain text from either PDF or TXT input bytes."""
    fname_lower = filename.lower()
    if fname_lower.endswith(".pdf") or file_content.startswith(b"%PDF"):
        try:
            doc = fitz.open(stream=file_content, filetype="pdf")
            pages_text = [page.get_text() for page in doc]
            doc.close()
            return "\n".join(pages_text)
        except Exception as e:
            log.warning("PyMuPDF failed to parse PDF: %s. Falling back to raw decode.", e)
            return file_content.decode("utf-8", errors="ignore")
    else:
        try:
            return file_content.decode("utf-8")
        except UnicodeDecodeError:
            return file_content.decode("latin-1", errors="ignore")


def parse_lab_report(file_content: bytes, filename: str = "") -> LabReportData:
    """
    Parse uploaded lab report bytes and extract structured ClinicalMarker objects.
    """
    text = extract_text_from_file(file_content, filename)
    report = LabReportData(raw_text=text)

    for item in MARKER_PATTERNS:
        name = item["name"]
        unit = item.get("unit", "")
        flag_attr = item.get("flag_attr")

        # Qualitative check first (e.g. "Positive" / "Reactive" — never append numeric units)
        qual_pattern = item.get("qualitative_pattern")
        if qual_pattern:
            q_match = qual_pattern.search(text)
            if q_match:
                val_str = q_match.group(1).capitalize()
                marker = ClinicalMarker(
                    name=name,
                    raw_match=q_match.group(0),
                    value=val_str,
                    numeric_value=None,
                    unit=unit if _is_numeric_value(val_str) else "",
                    is_abnormal=True,
                    interpretation=item.get("interp_high", "Abnormal / Positive result"),
                )
                report.markers.append(marker)
                if flag_attr:
                    setattr(report, flag_attr, True)
                continue

        # Qualitative microscopy / serology markers (Sputum AFB, KOH, SSS, Tzanck/DIF, ANA)
        if item.get("is_qualitative"):
            m = item["pattern"].search(text)
            if m:
                val = m.group(1).strip()
                val_low = val.lower()
                is_neg = (
                    any(neg in val_low for neg in ["negative", "not seen", "no hyphae", "not detected", "mtb not"])
                    or val_low == "0"
                )
                is_pos = (not is_neg) and any(
                    term in val_low
                    for term in [
                        "positive", "seen", "detected", "reactive", "multibacillary",
                        "giant", "acantholytic", "fish", "linear", "homogeneous",
                        "speckled", "hyphae", "spaghetti", "spores", "+", "1:", "mtb", "rifampicin",
                    ]
                )
                interp = item["interp_positive"] if is_pos else item["interp_normal"]
                if name == "CBNAAT / GeneXpert MTB/RIF" and is_pos and any(
                    rr in val_low for rr in ["rifampicin resist", "rif resist", "rr detected", "resistance detected", "mdr"]
                ):
                    report.rif_resistant_tb_flag = True
                    interp = "CRITICAL MDR/DR-TB ALERT: MTB Detected WITH Rifampicin Resistance — Immediate NTEP DR-TB Center & MGIT DST Referral!"
                marker = ClinicalMarker(
                    name=name,
                    raw_match=m.group(0),
                    value=val,
                    numeric_value=None,
                    unit=unit if _is_numeric_value(val) else "",
                    is_abnormal=is_pos,
                    interpretation=interp,
                )
                report.markers.append(marker)
                if is_pos and flag_attr:
                    setattr(report, flag_attr, True)
                    if name in ("Slit-Skin Smear (SSS)", "Sputum AFB", "CBNAAT / GeneXpert MTB/RIF"):
                        report.infection_flag = True
            continue

        # Standard quantitative regex
        pattern = item["pattern"]
        match = pattern.search(text)
        if not match:
            continue

        raw_match = match.group(0)
        num_str = match.group(1) if match.lastindex and match.lastindex >= 1 else None

        if not num_str:
            marker = ClinicalMarker(
                name=name,
                raw_match=raw_match,
                value="Positive",
                numeric_value=None,
                unit="",
                is_abnormal=True,
                interpretation=item.get("interp_high", "Abnormal result"),
            )
            report.markers.append(marker)
            if flag_attr:
                setattr(report, flag_attr, True)
            continue

        # Clean numeric string (strip <, >, whitespace, and commas in thousands like 14,800)
        clean_num = re.sub(r"[><,\s]", "", num_str)
        try:
            val_float = float(clean_num)
        except ValueError:
            val_float = None

        # Unit override if captured in regex
        if match.lastindex and match.lastindex >= 2 and match.group(2):
            unit = match.group(2).strip()

        # Handle platelet lakh conversion
        if name == "Platelet Count" and val_float is not None:
            if "lakh" in raw_match.lower() and val_float < 100.0:
                val_float = val_float * 100000.0

        # Assess abnormality
        is_abnormal = False
        interp = item.get("interp_normal", "Within normal reference range")

        thresh_high = item.get("threshold_high")
        thresh_low  = item.get("threshold_low")

        if val_float is not None:
            if thresh_high is not None and val_float > thresh_high:
                is_abnormal = True
                interp = item.get("interp_high", "Elevated value")
            elif thresh_low is not None and val_float < thresh_low:
                is_abnormal = True
                interp = item.get("interp_low", "Low / Deficient value")

        # Special critical glucose escalation checks
        if name in ("Fasting Blood Glucose (FPG)", "Blood Glucose (Random/PPBS)") and val_float is not None:
            if val_float >= 600.0:
                report.dka_hhs_flag = True
                interp = "CRITICAL HYPERGLYCEMIA (>=600 mg/dL — HHS / DKA Emergency Threshold)"
            elif val_float >= 250.0:
                report.diabetes_flag = True
                interp = "SEVERE HYPERGLYCEMIA (>=250 mg/dL — Immediately screen ketones/pH/HCO3 for DKA!)"
            elif val_float < 54.0:
                report.hypoglycemia_flag = True
                is_abnormal = True

        final_val = f"{val_float:.1f}" if val_float is not None else str(num_str).strip()
        final_unit = unit if _is_numeric_value(final_val) else ""
        marker = ClinicalMarker(
            name=name,
            raw_match=raw_match,
            value=final_val,
            numeric_value=val_float,
            unit=final_unit,
            is_abnormal=is_abnormal,
            interpretation=interp,
        )
        report.markers.append(marker)

        if is_abnormal and flag_attr:
            setattr(report, flag_attr, True)

    return report
