"""
report_parser.py — Modern Lab Report Extractor
==============================================
Uses PyMuPDF (fitz) to extract raw text from PDF and TXT lab reports,
and parses clinical biomarkers using robust regex patterns:
  - CRP (C-Reactive Protein)
  - RF (Rheumatoid Factor)
  - ESR (Erythrocyte Sedimentation Rate)
  - Hemoglobin / Hb
  - MCV (Mean Corpuscular Volume)
  - Ferritin
  - Platelets
  - PT / INR
  - HbA1c (Glycated Hemoglobin)
  - Beta-hCG (Pregnancy Marker)
  - Sputum AFB (Acid Fast Bacilli / TB)
  - KOH Mount (Fungal examination)
"""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf as fitz

log = logging.getLogger("report_parser")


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
        return {
            "name":           self.name,
            "raw_match":      self.raw_match,
            "value":          self.value,
            "numeric_value":  self.numeric_value,
            "unit":           self.unit,
            "is_abnormal":    self.is_abnormal,
            "interpretation": self.interpretation,
        }


@dataclass
class LabReportData:
    raw_text:         str
    markers:          list[ClinicalMarker] = field(default_factory=list)
    pregnancy_flag:   bool = False
    inflammatory_flag: bool = False
    anemia_flag:      bool = False
    bleeding_flag:    bool = False
    infection_flag:   bool = False

    def to_summary_string(self) -> str:
        """Format markers as concise text for RAG retrieval and LLM context."""
        if not self.markers:
            return "No specific laboratory markers extracted."
        parts = []
        for m in self.markers:
            status = " [ABNORMAL]" if m.is_abnormal else ""
            unit_str = f" {m.unit}" if m.unit else ""
            parts.append(f"{m.name}: {m.value}{unit_str}{status} ({m.interpretation})")
        return "; ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text":           self.raw_text[:2000],  # truncated for API response
            "markers":            [m.to_dict() for m in self.markers],
            "pregnancy_flag":     self.pregnancy_flag,
            "inflammatory_flag":  self.inflammatory_flag,
            "anemia_flag":        self.anemia_flag,
            "bleeding_flag":      self.bleeding_flag,
            "infection_flag":     self.infection_flag,
            "summary":            self.to_summary_string(),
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
        "interp_low": "Decreased Hemoglobin indicative of Pandu (Anemia)",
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
        "interp_low": "Microcytic red cells (Iron deficiency / Pandu)",
        "interp_high": "Macrocytic red cells (Vitamin B12/Folate deficiency)",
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
        "interp_low": "Thrombocytopenia (Raktapitta bleeding / hemorrhagic risk)",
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
        "interp_high": "Prolonged coagulation time (Bleeding disorder / Asadhya Raktapitta flag)",
        "interp_normal": "Normal coagulation ratio",
        "flag_attr": "bleeding_flag",
    },
    # 9. HbA1c
    {
        "name": "HbA1c (Glycated Hemoglobin)",
        "pattern": re.compile(
            r"(?:hba1c|glycated\s+hemoglobin|glycosylated\s+hemoglobin)[\s:]+([><]?\s*\d+(?:\.\d+)?)\s*%",
            re.IGNORECASE,
        ),
        "unit": "%",
        "threshold_high": 6.5,
        "interp_high": "Elevated HbA1c confirming Prameha (Diabetes Mellitus); sweet Avalehas contraindicated",
        "interp_normal": "Normal glycemic control",
    },
    # 10. Beta-hCG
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
        "interp_high": "Positive Beta-hCG confirming Pregnancy (Garbhini); activates strict Pregnancy safety layer",
        "interp_normal": "Negative Beta-hCG",
        "flag_attr": "pregnancy_flag",
    },
    # 11. Sputum AFB
    {
        "name": "Sputum AFB",
        "pattern": re.compile(
            r"(?:sputum\s+(?:for\s+)?afb|afb\s+(?:smear|stain))[\s:]+([1234]\+?|positive|seen|detected|negative|not\s+seen)",
            re.IGNORECASE,
        ),
        "unit": "stain",
        "interp_positive": "Acid Fast Bacilli detected confirming Rajayakshma / Pulmonary Tuberculosis (Infectious)",
        "interp_normal": "AFB negative",
        "flag_attr": "infection_flag",
    },
    # 12. KOH Mount
    {
        "name": "KOH Mount",
        "pattern": re.compile(
            r"(?:koh\s+mount|skin\s+scraping\s+(?:for\s+)?koh)[\s:]+(positive|seen|fungal\s+hyphae\s+seen|spores\s+seen|negative)",
            re.IGNORECASE,
        ),
        "unit": "microscopy",
        "interp_positive": "Fungal hyphae/spores seen confirming Dadru / Kshudra Kushtha (Dermatophytosis)",
        "interp_normal": "KOH negative",
        "flag_attr": "infection_flag",
    },
]


# ── Extraction Logic ──────────────────────────────────────────────────────────

def extract_text_from_file(file_content: bytes, filename: str = "") -> str:
    """Extract plain text from either PDF or TXT input bytes."""
    fname_lower = filename.lower()
    if fname_lower.endswith(".pdf") or file_content.startswith(b"%PDF"):
        try:
            doc = fitz.open(stream=file_content, filetype="pdf")
            pages_text = []
            for page in doc:
                pages_text.append(page.get_text())
            doc.close()
            return "\n".join(pages_text)
        except Exception as e:
            log.warning("PyMuPDF failed to parse PDF: %s. Falling back to raw decode.", e)
            return file_content.decode("utf-8", errors="ignore")
    else:
        # Plain text / UTF-8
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

        # Qualitative check first (e.g. "Positive" / "Reactive")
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
                    unit=unit,
                    is_abnormal=True,
                    interpretation=item.get("interp_high", "Abnormal / Positive result"),
                )
                report.markers.append(marker)
                if flag_attr:
                    setattr(report, flag_attr, True)
                continue

        # Sputum AFB / KOH qualitative handling
        if name in ("Sputum AFB", "KOH Mount"):
            m = item["pattern"].search(text)
            if m:
                val = m.group(1).strip()
                is_pos = any(term in val.lower() for term in ["positive", "seen", "1+", "2+", "3+", "4+"])
                interp = item["interp_positive"] if is_pos else item["interp_normal"]
                marker = ClinicalMarker(
                    name=name,
                    raw_match=m.group(0),
                    value=val,
                    numeric_value=None,
                    unit=unit,
                    is_abnormal=is_pos,
                    interpretation=interp,
                )
                report.markers.append(marker)
                if is_pos and flag_attr:
                    setattr(report, flag_attr, True)
            continue

        # Standard quantitative regex
        pattern = item["pattern"]
        match = pattern.search(text)
        if not match:
            continue

        raw_match = match.group(0)
        num_str = match.group(1) if match.lastindex and match.lastindex >= 1 else None

        if not num_str:
            # Matched a qualitative keyword in the primary pattern
            marker = ClinicalMarker(
                name=name,
                raw_match=raw_match,
                value="Positive",
                numeric_value=None,
                unit=unit,
                is_abnormal=True,
                interpretation=item.get("interp_high", "Abnormal result"),
            )
            report.markers.append(marker)
            if flag_attr:
                setattr(report, flag_attr, True)
            continue

        # Clean numeric string
        clean_num = re.sub(r"[><,\s]", "", num_str)
        try:
            val_float = float(clean_num)
        except ValueError:
            val_float = None

        # Unit override if captured in regex
        if match.lastindex and match.lastindex >= 2 and match.group(2):
            unit = match.group(2).strip()

        # Handle platelet lakh conversion if present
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

        marker = ClinicalMarker(
            name=name,
            raw_match=raw_match,
            value=f"{val_float:.1f}" if val_float is not None else num_str,
            numeric_value=val_float,
            unit=unit,
            is_abnormal=is_abnormal,
            interpretation=interp,
        )
        report.markers.append(marker)

        if is_abnormal and flag_attr:
            setattr(report, flag_attr, True)

    return report
