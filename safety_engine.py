"""
safety_engine.py — Deterministic 6-Layer Clinical Safety Guardrail Engine
========================================================================
100% deterministic rule-based clinical safety evaluation for Ayurvedic CDSS.
Zero LLM dependency. Evaluates patient demographics, physiological states,
seasonal chronobiology (Ritucharya), formulation contraindications, and
emergency/Asadhya status from classical Samhitas.

6 Safety Layers:
  1. Pregnancy & Lactation Safety Guardrail
  2. Pediatric Dosage Calculation (Sharangdhara Samhita Matra Reduction)
  3. Ritucharya (Seasonal Chronobiology Contraindications)
  4. Anupana & Formulation-Specific Contraindications
  5. Emergency / Asadhya Referral Alert
  6. Rasa-Shastra / Metal & Tikshna Herb Toxicity Guardrail
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

log = logging.getLogger("safety_engine")


# ── Alert Severity Enums ──────────────────────────────────────────────────────

class AlertSeverity(str, Enum):
    CRITICAL_BLOCK = "CRITICAL_BLOCK"   # Strict contraindication; must not administer
    EMERGENCY_RED  = "EMERGENCY_RED"    # Asadhya / life-threatening condition; emergency referral
    WARNING        = "WARNING"          # Significant precaution / dosage modification
    CAUTION        = "CAUTION"          # Mild dietary / seasonal note


class SafetyLayer(str, Enum):
    PREGNANCY_LACTATION = "Pregnancy & Lactation"
    PEDIATRIC_DOSAGE    = "Pediatric Dosage (Sharangdhara Samhita)"
    RITUCHARYA         = "Ritucharya (Seasonal)"
    ANUPANA_SPECIFIC    = "Formulation & Anupana Contraindications"
    ASADHYA_EMERGENCY   = "Emergency / Asadhya Referral"
    TOXICITY_HERB_METAL = "Rasa-Shastra & Heavy Metal Caution"


@dataclass
class SafetyAlert:
    layer:            SafetyLayer
    severity:         AlertSeverity
    title:            str
    description:      str
    formulation:      str | None = None
    classical_source: str | None = None
    action_required:  str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer":            self.layer.value,
            "severity":         self.severity.value,
            "title":            self.title,
            "description":      self.description,
            "formulation":      self.formulation,
            "classical_source": self.classical_source,
            "action_required":  self.action_required,
        }


@dataclass
class PatientProfile:
    age:                  float
    gender:               str
    is_pregnant:          bool = False
    is_lactating:         bool = False
    ritu:                 str | None = None  # e.g., Hemanta, Shishira, Vasanta, Grishma, Varsha, Sharad
    symptoms:             list[str] = field(default_factory=list)
    known_conditions:     list[str] = field(default_factory=list)  # e.g., diabetes, hypertension, ama_avastha


@dataclass
class SafetyReport:
    is_safe:            bool
    has_critical_block: bool
    has_emergency_alert: bool
    alerts:             list[SafetyAlert] = field(default_factory=list)
    pediatric_factor:   float | None = None
    pediatric_formula:  str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_safe":             self.is_safe,
            "has_critical_block":  self.has_critical_block,
            "has_emergency_alert": self.has_emergency_alert,
            "alerts":              [a.to_dict() for a in self.alerts],
            "pediatric_factor":    self.pediatric_factor,
            "pediatric_formula":   self.pediatric_formula,
        }


# ── Classical Knowledge Bases ─────────────────────────────────────────────────

# Formulations strictly contraindicated in pregnancy / early gestation
PREGNANCY_CONTRAINDICATED_FORMULATIONS: dict[str, str] = {
    "yogaraja guggulu":     "Contains Guggulu, Chitraka and hot Ushna-virya spices which stimulate uterine contractions.",
    "chandrakala rasa":     "Rasa-shastra formulation containing Parada, Gandhaka, Tamra bhasma; contraindicated in pregnancy.",
    "arogyavardhini vati":  "Contains Katuki (potent purgative) and Parada/Tamar/Abhraka bhasmas; risk of teratogenicity.",
    "shankha vati":         "Contains Kshaara and Vatsanabha (Aconite); potent gastric stimulant unsafe in pregnancy.",
    "kankayana vati":       "Contains Bhallataka (marking nut) and Jayapala; strictly Garbhapataka (abortifacient).",
    "kaishore guggulu":     "Contains Guggulu and Danti/Trivrit; stimulating to pelvic blood flow.",
    "triphala guggulu":     "Contains Guggulu with mild pelvic decongestant action; avoid in first/second trimesters.",
    "sukumara ghrita":      "Contains Eranda (castor root) with Apana-vayu downward stimulating property.",
    "nimbadi kashaya":      "Excessively Tikta/Katu drugs can produce garbhashaya sankocha (uterine contractions).",
    "chitrakadi vati":      "Chitraka (Plumbago zeylanica) is a classical Garbhashaya-Sankochaka (uterine stimulant).",
    "mahasudharshana vati": "Contains intense bitter febrifuges and heavy detoxifying alkaloids; avoid in pregnancy.",
    "shodhana":             "Panchakarma Shodhana (Vamana, Virechana, Basti, Nasya, Raktamokshana) is contraindicated in pregnancy (Ca.Sha. 8).",
}

# Formulations with caution in lactation (Stanyadosha / infant transmission)
LACTATION_CONTRAINDICATED_FORMULATIONS: dict[str, str] = {
    "arogyavardhini vati":  "Katuki and metal bhasmas can permeate into Stanya (breast milk), causing infant diarrhea.",
    "chandrakala rasa":     "Heavy metal bhasma nanoparticles can pass into maternal breast milk.",
    "kankayana vati":       "Toxic phytochemicals in Bhallataka may excrete into breast milk and cause infant colic.",
    "shankha vati":         "Vatsanabha alkaloids enter maternal milk.",
}

# Seasonal contraindications (Ritucharya per Charaka Samhita Sutrasthana 6)
RITU_CONTRAINDICATIONS: dict[str, dict[str, str]] = {
    "hemanta": {
        "contraindicated": "Sheeta (cold) Kashayas, cold Lepas, cold Anupanas, Laghu (light/fasting) diet",
        "reason": "Jatharagni is strong; Sheeta Virya suppresses digestive fire and increases Vata in cold climate.",
        "source": "Charaka Samhita, Sutrasthana 6/9-18",
    },
    "shishira": {
        "contraindicated": "Sheeta virya herbs, raw foods, chilled anupana, Vata-aggravating bitter decoctions",
        "reason": "Cold seasonal atmosphere requires Ushna-Snigdha ahara and warm liquid decoctions.",
        "source": "Charaka Samhita, Sutrasthana 6/19-21",
    },
    "vasanta": {
        "contraindicated": "Guru (heavy), Snigdha (oily/unctuous), Madhura (excess sweet), Diwaswapna (day sleep)",
        "reason": "Kapha prakopa ritu; unctuous heavy medicated ghritas aggravate accumulated Kapha.",
        "source": "Charaka Samhita, Sutrasthana 6/22-26",
    },
    "grishma": {
        "contraindicated": "Ushna (hot), Tikshna (penetrating), Katu (pungent), Lavana (salty) drugs, Swedana, Atapa",
        "reason": "Sun dehydrates Bala and aggravates Vata/Pitta. Highly heating formulations trigger bleeding/hyperacidity.",
        "source": "Charaka Samhita, Sutrasthana 6/27-32",
    },
    "varsha": {
        "contraindicated": "Undigested heavy foods, excessive fluid intake, cold river water, day sleep",
        "reason": "Agni is naturally weak (Mandagni) due to atmospheric humidity; Deepana-Pachana mandatory before Brimhana.",
        "source": "Charaka Samhita, Sutrasthana 6/33-40",
    },
    "sharad": {
        "contraindicated": "Ushna-Tikshna spices, pungent Asavas, direct midday sun, heavy curd/oils",
        "reason": "Pitta prakopa ritu; natural Pitta surge can trigger Raktapitta and inflammatory flare-ups.",
        "source": "Charaka Samhita, Sutrasthana 6/41-48",
    },
}

# Anupana & Specific Contraindication mapping
ANUPANA_CONTRAINDICATION_RULES: dict[str, dict[str, str]] = {
    "cold_anupana": {
        "title": "Cold Anupana Strictly Prohibited",
        "detail": "Must be taken with Ushnodaka (warm water), Sunthi jala, or designated warm Kwatha. Cold water precipitates Ama.",
        "source": "Bhavaprakasha, Mishra Prakarana",
    },
    "pregnancy": {
        "title": "Contraindicated in Pregnancy",
        "detail": "Formulation has uterine contracting or embryotoxic properties.",
        "source": "Charaka Samhita, Sharira Sthana 8",
    },
    "diabetes_mellitus": {
        "title": "Contraindicated in Prameha / Diabetes Mellitus",
        "detail": "Formulation contains high sugar, jaggery (Guda), or honey base; substitute with sugar-free Kwatha or Churna.",
        "source": "Bhaishajya Ratnavali, Prameha Chikitsa",
    },
    "prameha": {
        "title": "Contraindicated in Prameha / Diabetes Mellitus",
        "detail": "Avoid Avaleha or high-glycemic sweet anupanas; use Madhu-free decoctions.",
        "source": "Charaka Samhita, Chikitsa Sthana 6",
    },
    "ama_avastha": {
        "title": "Contraindicated in Acute Ama Avastha",
        "detail": "Ghrita/Snehana or Brimhana therapy during acute Ama will worsen Agnimandya and endotoxin blockage. Administer Langhana/Pachana first.",
        "source": "Madhava Nidana, Amavata Nidana & Charaka Chikitsa 3",
    },
    "hyperacidity": {
        "title": "Contraindicated in Amlapitta / Severe Hyperacidity",
        "detail": "High-acid fermented Asava/Arishta or Tikshna Ksharas will aggravate mucosal ulceration.",
        "source": "Charaka Samhita, Chikitsa Sthana 15",
    },
    "renal_calculi": {
        "title": "Caution in Renal Calculi / Impairment",
        "detail": "Calcium-rich Shankha/Pravala compounds require caution with adequate diuresis.",
        "source": "Sushruta Samhita, Nidana Sthana 3",
    },
    "severe_constipation": {
        "title": "Contraindicated in Severe Vibandha",
        "detail": "Astringent (Kashaya) formulations without Anulomana will worsen constipation.",
        "source": "Charaka Samhita, Chikitsa Sthana 19",
    },
}


# ── Core Safety Evaluator ─────────────────────────────────────────────────────

class SafetyEngine:
    """
    100% deterministic rule-based clinical safety evaluation engine.
    Applies 6 distinct clinical safety layers across patient profile and
    retrieved Ayurvedic Vyadhi/Chikitsa metadata.
    """

    def evaluate(
        self,
        patient: PatientProfile,
        retrieved_vyadhis: list[Any],
    ) -> SafetyReport:
        alerts: list[SafetyAlert] = []
        has_critical_block = False
        has_emergency_alert = False

        # Normalize formulations from retrieved vyadhis
        chikitsa_items: list[dict[str, Any]] = []
        for v in retrieved_vyadhis:
            chikitsa_raw = getattr(v, "chikitsa", [])
            if isinstance(chikitsa_raw, list):
                for item in chikitsa_raw:
                    if isinstance(item, dict):
                        chikitsa_items.append(item)

        # ── LAYER 1: Pregnancy & Lactation Safety Guardrail ──────────────────
        if patient.is_pregnant:
            # Check contraindicated formulations
            for item in chikitsa_items:
                fname = item.get("formulation", "").lower().strip()
                for contra_name, reason in PREGNANCY_CONTRAINDICATED_FORMULATIONS.items():
                    if contra_name in fname:
                        has_critical_block = True
                        alerts.append(
                            SafetyAlert(
                                layer=SafetyLayer.PREGNANCY_LACTATION,
                                severity=AlertSeverity.CRITICAL_BLOCK,
                                title=f"Pregnancy Block: {item.get('formulation')}",
                                description=(
                                    f"Formulation '{item.get('formulation')}' is strictly contraindicated in pregnancy. "
                                    f"Classical Reason: {reason}"
                                ),
                                formulation=item.get("formulation"),
                                classical_source="Charaka Samhita, Sharira Sthana, Adhyaya 8",
                                action_required="DO NOT PRESCRIBE. Withhold or substitute with safe Garbhini-approved alternatives (e.g., Mudga Yusha, Draksha Kwatha).",
                            )
                        )

            # Check explicit contraindications array in metadata
            for item in chikitsa_items:
                contra_list = [c.lower() for c in item.get("contraindications", [])]
                if "pregnancy" in contra_list or "garbhini" in contra_list:
                    has_critical_block = True
                    alerts.append(
                        SafetyAlert(
                            layer=SafetyLayer.PREGNANCY_LACTATION,
                            severity=AlertSeverity.CRITICAL_BLOCK,
                            title=f"Metadata Contraindication: {item.get('formulation')}",
                            description=f"Formulation explicitly lists pregnancy in its Samhita contraindications.",
                            formulation=item.get("formulation"),
                            classical_source=item.get("citation", "Classical Samhita"),
                            action_required="BLOCKED: Remove formulation from clinical prescription.",
                        )
                    )

        if patient.is_lactating:
            for item in chikitsa_items:
                fname = item.get("formulation", "").lower().strip()
                for contra_name, reason in LACTATION_CONTRAINDICATED_FORMULATIONS.items():
                    if contra_name in fname:
                        alerts.append(
                            SafetyAlert(
                                layer=SafetyLayer.PREGNANCY_LACTATION,
                                severity=AlertSeverity.WARNING,
                                title=f"Lactation Caution: {item.get('formulation')}",
                                description=f"Formulation requires caution during breastfeeding. Reason: {reason}",
                                formulation=item.get("formulation"),
                                classical_source="Kashyapa Samhita, Khila Sthana",
                                action_required="Verify Stanyashodhana status or use minimal dose under close monitoring.",
                            )
                        )

        # ── LAYER 2: Pediatric Dosage Guardrail (Sharangdhara Samhita) ────────
        pediatric_factor = None
        pediatric_formula = None
        if patient.age < 16:
            age = max(0.1, patient.age)
            if age < 1.0:
                # Infant (Ksheerapa)
                pediatric_factor = 0.08  # ~1/12th adult dose
                pediatric_formula = "Ksheerapa Matra: ~1/12th of adult dose (measured in Ratti/drops)"
            else:
                # Sharangdhara Samhita rule: Age / 16 of adult dose
                pediatric_factor = round(age / 16.0, 3)
                pediatric_formula = f"Sharangdhara Samhita: (Age {age:.1f} / 16) = {pediatric_factor * 100:.1f}% of Adult Matra"

            alerts.append(
                SafetyAlert(
                    layer=SafetyLayer.PEDIATRIC_DOSAGE,
                    severity=AlertSeverity.WARNING,
                    title=f"Pediatric Matra Reduction Required (Age {patient.age:.0f})",
                    description=(
                        f"Patient is under 16 years old. Standard adult dosages in Samhitas must be scaled down. "
                        f"Recommended Scale: {pediatric_factor * 100:.1f}% of standard adult dose ({pediatric_formula})."
                    ),
                    classical_source="Sharangdhara Samhita, Purva Khanda, Adhyaya 6 (Aushadha Matra)",
                    action_required=f"Scale all adult tablet/kashaya dosages down by factor of {pediatric_factor:.2f}.",
                )
            )

        # ── LAYER 3: Ritucharya (Seasonal Chronobiology Contraindications) ───
        if patient.ritu:
            ritu_key = patient.ritu.lower().strip()
            if ritu_key in RITU_CONTRAINDICATIONS:
                info = RITU_CONTRAINDICATIONS[ritu_key]
                # Check for cold anupana warnings in Hemanta/Shishira
                if ritu_key in ("hemanta", "shishira"):
                    for item in chikitsa_items:
                        contras = [c.lower() for c in item.get("contraindications", [])]
                        if "cold_anupana" in contras or "sheeta_anupana" in contras:
                            alerts.append(
                                SafetyAlert(
                                    layer=SafetyLayer.RITUCHARYA,
                                    severity=AlertSeverity.CAUTION,
                                    title=f"Ritucharya ({patient.ritu.capitalize()}): Warm Anupana Mandatory",
                                    description=(
                                        f"In {patient.ritu.capitalize()} Ritu, {info['reason']}. "
                                        f"Formulation '{item.get('formulation')}' requires strictly warm water (Ushnodaka) or ginger water."
                                    ),
                                    formulation=item.get("formulation"),
                                    classical_source=info["source"],
                                    action_required="Ensure patient takes medication strictly with warm/boiled water.",
                                )
                            )
                elif ritu_key == "grishma":
                    # Check for heating formulations
                    for item in chikitsa_items:
                        fname = item.get("formulation", "").lower()
                        if any(k in fname for k in ["bhallataka", "chitraka", "kashis"]):
                            alerts.append(
                                SafetyAlert(
                                    layer=SafetyLayer.RITUCHARYA,
                                    severity=AlertSeverity.WARNING,
                                    title=f"Ritucharya (Grishma): Ushna Formulation Caution",
                                    description=(
                                        f"In Grishma Ritu, heating drugs aggravate Pitta and dehydrate Bala. "
                                        f"{item.get('formulation')} is Ushna/Tikshna; monitor for burning sensation or epistaxis."
                                    ),
                                    formulation=item.get("formulation"),
                                    classical_source=info["source"],
                                    action_required="Provide Sheetala anupana (Milk, Gulaab jala, Draksha) to balance Ushna virya.",
                                )
                            )

        # ── LAYER 4: Anupana & Specific Contraindication Checks ───────────────
        patient_conditions_normalized = [c.lower() for c in patient.known_conditions]
        for item in chikitsa_items:
            fname = item.get("formulation", "")
            contra_list = item.get("contraindications", [])
            for c in contra_list:
                c_norm = c.lower().strip()
                if c_norm in ANUPANA_CONTRAINDICATION_RULES:
                    rule = ANUPANA_CONTRAINDICATION_RULES[c_norm]
                    # If this condition applies to the patient
                    matches_patient = (
                        (c_norm == "cold_anupana")
                        or (c_norm == "pregnancy" and patient.is_pregnant)
                        or any(c_norm in cond for cond in patient_conditions_normalized)
                    )
                    if matches_patient:
                        severity = AlertSeverity.CRITICAL_BLOCK if c_norm == "pregnancy" else AlertSeverity.WARNING
                        if severity == AlertSeverity.CRITICAL_BLOCK:
                            has_critical_block = True
                        alerts.append(
                            SafetyAlert(
                                layer=SafetyLayer.ANUPANA_SPECIFIC,
                                severity=severity,
                                title=f"{fname}: {rule['title']}",
                                description=f"Formulation contraindication '{c}' active: {rule['detail']}",
                                formulation=fname,
                                classical_source=rule["source"],
                                action_required=f"Review formulation '{fname}' against contraindication '{c}'.",
                            )
                        )

        # ── LAYER 5: Emergency / Asadhya Referral Guardrail ───────────────────
        for v in retrieved_vyadhis:
            is_asadhya = getattr(v, "is_asadhya", False)
            if is_asadhya:
                has_emergency_alert = True
                v_name = getattr(v, "vyadhi_name", "Unknown Vyadhi")
                s_name = getattr(v, "sanskrit_name", "")
                asadhya_note = getattr(v, "asadhya_note", "") or "Condition carries life-threatening or incurable prognosis."
                citation = getattr(v, "citation", "Classical Samhita")

                alerts.append(
                    SafetyAlert(
                        layer=SafetyLayer.ASADHYA_EMERGENCY,
                        severity=AlertSeverity.EMERGENCY_RED,
                        title=f"🚨 EMERGENCY ALERT: {v_name} ({s_name}) is ASADHYA (Incurable / Emergency)",
                        description=(
                            f"Classical Prognosis Alert: {v_name} has complications flagged as Asadhya. "
                            f"Samhita Note: \"{asadhya_note}\""
                        ),
                        formulation=None,
                        classical_source=citation,
                        action_required="URGENT: Advise immediate specialist hospital referral for tertiary evaluation and emergency clinical stabilization.",
                    )
                )

        # ── LAYER 6: Rasa-Shastra / Metallic Bhasma Caution ──────────────────
        for item in chikitsa_items:
            fname = item.get("formulation", "")
            fname_lower = fname.lower()
            if any(term in fname_lower for term in ["rasa", "bhasma", "kajjali", "sindhura"]):
                alerts.append(
                    SafetyAlert(
                        layer=SafetyLayer.TOXICITY_HERB_METAL,
                        severity=AlertSeverity.CAUTION,
                        title=f"Rasa-Shastra Quality Assurance: {fname}",
                        description=(
                            f"'{fname}' is a herbo-mineral formulation. Ensure manufacturer GMP certification, "
                            f"standard Bhasma Pariksha (Varitara, Rekhapurna), and adhere strictly to maximum therapeutic duration."
                        ),
                        formulation=fname,
                        classical_source="Rasaratna Samucchaya, Adhyaya 8",
                        action_required="Confirm standard GMP sourcing and monitor liver/renal markers in long-term therapy.",
                    )
                )

        is_safe = (not has_critical_block) and (not has_emergency_alert)

        return SafetyReport(
            is_safe=is_safe,
            has_critical_block=has_critical_block,
            has_emergency_alert=has_emergency_alert,
            alerts=alerts,
            pediatric_factor=pediatric_factor,
            pediatric_formula=pediatric_formula,
        )
