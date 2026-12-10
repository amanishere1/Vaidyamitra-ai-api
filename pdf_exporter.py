"""
pdf_exporter.py — VaidyaMitra Structured Clinical Case Record PDF Generator
===========================================================================
Generates crisp, printer-friendly A4 clinical PDF records using PyMuPDF (fitz/pymupdf)
Story engine with full Unicode Devanagari (Sanskrit/Hindi) + Latin typography.

Strictly preserves Zero-Chikitsa Safety Mode: captures 8-Step Rogi intake,
Red-Flag emergency & rule-out guardrails, PyMuPDF biomarkers, #1-#3 Samhita
diagnostic matches, Tri-Samhita Acharya citations, AyurParam synthesis,
and Ashtasthana + modern physical examination checklists (no drugs/Pathya).
"""

from __future__ import annotations

import datetime
import html
import io
import re
from pathlib import Path
from typing import Any

import pymupdf

_NUMERIC_VALUE_RE = re.compile(r"^[<>]?\s*\d+(?:\.\d+)?$")


def _esc(val: Any) -> str:
    """Safely escape text for MuPDF HTML rendering."""
    if val is None:
        return ""
    return html.escape(str(val), quote=True)


def _find_unicode_font() -> tuple[str | None, str | None]:
    """Locate a Devanagari + Latin Unicode font across Windows, Linux, and macOS."""
    candidates = [
        (r"C:\Windows\Fonts", "Nirmala.ttc"),
        (r"C:\Windows\Fonts", "mangal.ttf"),
        (r"C:\Windows\Fonts", "arial.ttf"),
        ("/usr/share/fonts/truetype/noto", "NotoSansDevanagari-Regular.ttf"),
        ("/usr/share/fonts/truetype/noto", "NotoSans-Regular.ttf"),
        ("/usr/share/fonts/truetype/dejavu", "DejaVuSans.ttf"),
        ("/System/Library/Fonts", "Kohinoor.ttc"),
    ]
    for folder, filename in candidates:
        p = Path(folder) / filename
        if p.exists() and p.is_file():
            return str(p.parent), filename
    return None, None


def _is_numeric_val(val: Any) -> bool:
    return bool(_NUMERIC_VALUE_RE.match(str(val or "").strip()))


def _format_age_sex(patient: dict[str, Any], demo: dict[str, Any]) -> str:
    age = patient.get("age") if patient.get("age") is not None else demo.get("age")
    sex = (patient.get("gender") or demo.get("sex") or "").strip()
    age_part = (
        f"{int(age)} yrs"
        if isinstance(age, (int, float)) and float(age).is_integer()
        else (f"{age} yrs" if age not in (None, "") else "Age N/S")
    )
    sex_part = sex.capitalize() if sex else "Sex N/S"
    extra: list[str] = []
    if patient.get("is_pregnant") or demo.get("is_pregnant"):
        extra.append("Pregnant")
    if patient.get("is_lactating") or demo.get("is_lactating"):
        extra.append("Lactating")
    suffix = f" ({', '.join(extra)})" if extra else ""
    return f"{age_part} / {sex_part}{suffix}"


def _build_intake_rows(case_sheet: dict[str, Any], patient: dict[str, Any]) -> list[tuple[str, str]]:
    """Build concise label-value rows covering filled fields of the 8-Step Case Sheet."""
    demo = case_sheet.get("demographics") or {}
    pc = case_sheet.get("presenting_complaint") or {}
    hpc = case_sheet.get("hpc_socrates") or {}
    pmh = case_sheet.get("pmh") or {}
    drugs = case_sheet.get("drug_allergy") or {}
    fhx = case_sheet.get("family_history") or {}
    soc = case_sheet.get("social_personal") or {}
    ros = case_sheet.get("ros") or {}

    rows: list[tuple[str, str]] = []

    name = (demo.get("name") or patient.get("name") or "").strip() or "Unidentified Patient"
    rows.append(("1. Patient Name & ID", f"{name} ({_format_age_sex(patient, demo)})"))

    meta_bits = []
    occ = (demo.get("occupation") or patient.get("occupation") or "").strip()
    desha = (demo.get("location_desha") or patient.get("location_desha") or "").strip()
    ritu = (demo.get("ritu") or patient.get("ritu") or "").strip()
    if occ:
        meta_bits.append(f"Occupation: {occ}")
    if desha:
        meta_bits.append(f"Desha: {desha}")
    if ritu:
        meta_bits.append(f"Ritu: {ritu}")
    if meta_bits:
        rows.append(("1b. Desha–Kala Context", " | ".join(meta_bits)))

    complaint = (pc.get("complaint") or patient.get("lakshanas") or "").strip()
    duration = (pc.get("duration") or "").strip()
    if complaint:
        rows.append(("2. Chief Complaint", f"{complaint}" + (f" [Duration: {duration}]" if duration else "")))

    hpc_bits = []
    if hpc.get("site"):
        hpc_bits.append(f"Site: {hpc['site']}")
    if hpc.get("onset"):
        hpc_bits.append(f"Onset: {hpc['onset']}")
    if hpc.get("character"):
        chars = hpc["character"] if isinstance(hpc["character"], list) else [hpc["character"]]
        if chars:
            hpc_bits.append(f"Character: {', '.join(chars)}")
    if hpc.get("radiation"):
        hpc_bits.append(f"Radiation: {hpc['radiation']}")
    if hpc.get("associations"):
        hpc_bits.append(f"Associations: {hpc['associations']}")
    if hpc.get("periodicity"):
        hpc_bits.append(f"Periodicity: {hpc['periodicity']}")
    if hpc.get("aggravating_factors"):
        hpc_bits.append(f"Aggravating: {hpc['aggravating_factors']}")
    if hpc.get("relieving_factors"):
        hpc_bits.append(f"Relieving: {hpc['relieving_factors']}")
    if hpc.get("severity") is not None:
        hpc_bits.append(f"Severity: {hpc['severity']}/10")
    if hpc.get("previous_treatments"):
        hpc_bits.append(f"Prior Rx: {hpc['previous_treatments']}")
    if hpc_bits:
        rows.append(("3. HPC (SOCRATES)", " | ".join(hpc_bits)))

    pmh_bits = []
    if pmh.get("conditions"):
        pmh_bits.append(", ".join(pmh["conditions"]))
    if pmh.get("surgeries"):
        pmh_bits.append(f"Surgeries: {pmh['surgeries']}")
    if pmh.get("infectious_history"):
        pmh_bits.append(f"Infectious Hx: {pmh['infectious_history']}")
    if pmh_bits:
        rows.append(("4. Past Medical Hx", " | ".join(pmh_bits)))

    drug_bits = []
    if drugs.get("current_medications"):
        drug_bits.append(f"Current Meds: {drugs['current_medications']}")
    if drugs.get("allergies"):
        drug_bits.append(f"Allergies: {drugs['allergies']}")
    if drug_bits:
        rows.append(("5. Drugs & Allergies", " | ".join(drug_bits)))

    fhx_bits = []
    if fhx.get("conditions"):
        fhx_bits.append(", ".join(fhx["conditions"]))
    if fhx.get("notes"):
        fhx_bits.append(fhx["notes"])
    if fhx_bits:
        rows.append(("6. Family Hx (Kulaja)", " | ".join(fhx_bits)))

    soc_map = [
        ("exposures", "Exposures"),
        ("smoking_tobacco", "Tobacco"),
        ("alcohol", "Alcohol"),
        ("diet_habits", "Nidana/Diet"),
        ("sleep_pattern", "Sleep"),
        ("adls_exercise", "ADLs"),
        ("travel_history", "Travel"),
        ("sexual_history", "Obs/Gyn"),
    ]
    soc_bits = [f"{lbl}: {soc[k]}" for k, lbl in soc_map if isinstance(soc.get(k), str) and soc[k].strip()]
    if soc_bits:
        rows.append(("7. Personal / Social", " | ".join(soc_bits)))

    ros_bits = []
    for sys_name, items in ros.items():
        if isinstance(items, list) and items:
            ros_bits.append(f"{sys_name.upper()}: {', '.join(items)}")
    if ros_bits:
        rows.append(("8. Review of Systems", " | ".join(ros_bits)))

    return rows


def _render_list_items(items: list[str], empty_msg: str) -> str:
    if not items:
        return f"<p class='muted'><i>{_esc(empty_msg)}</i></p>"
    lis = "".join(f"<li>{_esc(item)}</li>" for item in items)
    return f"<ul class='compact-list'>{lis}</ul>"


def _render_html_pages(payload: dict[str, Any], font_filename: str | None) -> list[str]:
    """Assemble structured clinical HTML pages for isolated MuPDF Story rendering."""
    case_sheet = payload.get("case_sheet") or {}
    patient = payload.get("patient") or {}
    demo = case_sheet.get("demographics") or {}

    retrieval = payload.get("retrieval") or {}
    rag_result = payload.get("rag_result") or {}
    matches = retrieval.get("matches") or rag_result.get("top_matches") or []
    top_match = matches[0] if matches else None
    other_matches = matches[1:3] if len(matches) > 1 else []

    is_verified = retrieval.get("is_verified", rag_result.get("is_verified", True))
    is_exploratory = bool(
        payload.get("exploratory_mode")
        or retrieval.get("exploratory_mode")
        or (not is_verified)
    )
    verif_status = retrieval.get("verification_status") or rag_result.get("verification_status") or "Verified Samhita Retrieval"

    safety = payload.get("safety_report") or payload.get("safety") or {}
    emergency_referrals = safety.get("emergency_referrals") or []
    rule_out_prompts = safety.get("rule_out_prompts") or []
    env_notes = safety.get("environmental_notes") or []
    triage_level = safety.get("triage_level") or ("CRITICAL EMERGENCY" if emergency_referrals else "STANDARD TRIAGE")

    lab_report = payload.get("lab_report") or {}
    lab_markers = lab_report.get("markers") or []

    synthesis = payload.get("clinical_synthesis") or rag_result.get("clinical_synthesis") or {}
    summary_text = synthesis.get("clinical_summary") or payload.get("clinical_summary") or ""
    if synthesis.get("is_fallback"):
        synth_model = "Exploratory Guardrail Synthesis" if is_exploratory else "Deterministic Samhita Synthesis"
    else:
        synth_model = synthesis.get("model") or "AyurParam 2.9B"

    timestamp = datetime.datetime.now().strftime("%d %b %Y • %I:%M %p")
    font_rule = (
        f"@font-face {{ font-family: 'VaidyaUnicode'; src: url({font_filename}); }}\n"
        if font_filename
        else ""
    )
    font_stack = "'VaidyaUnicode', sans-serif" if font_filename else "sans-serif"

    # Intake Table HTML
    intake_rows = _build_intake_rows(case_sheet, patient)
    intake_html = "".join(
        f"<tr><td class='lbl'>{_esc(lbl)}</td><td class='val'>{_esc(val)}</td></tr>"
        for lbl, val in intake_rows
    )

    # Alerts HTML (Emergency + Mandatory Rule-Outs)
    alerts_html = ""
    if emergency_referrals:
        em_cards = "".join(
            f"<div class='alert-red'><div class='alert-title'>CRITICAL EMERGENCY: {_esc(a.get('title'))}</div>"
            f"<div class='alert-body'>{_esc(a.get('description'))}</div>"
            + (f"<div class='alert-action'><b>Required Action:</b> {_esc(a.get('action_required'))}</div>" if a.get("action_required") else "")
            + (f"<div class='alert-src'>Classical / Clinical Source: {_esc(a.get('classical_source') or a.get('source'))}</div>" if (a.get("classical_source") or a.get("source")) else "")
            + "</div>"
            for a in emergency_referrals
        )
        alerts_html += em_cards

    if rule_out_prompts:
        ro_cards = "".join(
            f"<div class='alert-amber'><div class='alert-title'>{_esc(a.get('title'))}</div>"
            f"<div class='alert-body'>{_esc(a.get('description'))}</div>"
            + (f"<div class='alert-action'><b>Required Action:</b> {_esc(a.get('action_required'))}</div>" if a.get("action_required") else "")
            + (f"<div class='alert-src'>Classical / Clinical Source: {_esc(a.get('classical_source') or a.get('source'))}</div>" if (a.get("classical_source") or a.get("source")) else "")
            + "</div>"
            for a in rule_out_prompts
        )
        alerts_html += ro_cards

    # Lab Report Table HTML
    lab_html = ""
    if lab_markers:
        lab_rows = []
        for m in lab_markers:
            val_str = str(m.get("value") or "")
            unit_str = str(m.get("unit") or "").strip()
            display_val = f"{val_str} {unit_str}".strip() if (_is_numeric_val(val_str) and unit_str) else val_str
            is_abn = bool(m.get("is_abnormal"))
            status_cls = "badge-abn" if is_abn else "badge-ok"
            status_txt = "ABNORMAL" if is_abn else "NORMAL"
            lab_rows.append(
                f"<tr>"
                f"<td class='lab-name'>{_esc(m.get('name'))}</td>"
                f"<td class='lab-val'><b>{_esc(display_val)}</b></td>"
                f"<td class='lab-st'><span class='{status_cls}'>{status_txt}</span></td>"
                f"<td class='lab-int'>{_esc(m.get('interpretation'))}</td>"
                f"</tr>"
            )
        lab_html = (
            "<h3>PyMuPDF Extracted Lab Biomarkers</h3>"
            "<table class='data-table'><tbody>"
            "<tr class='tbl-hdr'><th width='26%'>Biomarker</th><th width='14%'>Value</th><th width='12%'>Status</th><th width='48%'>Clinical Interpretation</th></tr>"
            + "".join(lab_rows)
            + "</tbody></table>"
        )

    # Hero Primary Diagnosis & Subtypes HTML
    primary_html = ""
    tri_samhita_html = ""
    workup_html = ""
    if top_match:
        pct = float(top_match.get("match_percentage") or 0.0)
        matched_lak = ", ".join(top_match.get("matched_lakshanas") or [])
        matched_mrk = ", ".join(top_match.get("matched_markers") or [])
        subtypes = top_match.get("subtypes_summary") or {}
        subtypes_parts = []
        if isinstance(subtypes, dict):
            for k, vals in subtypes.items():
                if isinstance(vals, list) and vals:
                    title = k.replace("_", " ").title()
                    subtypes_parts.append(f"<b>{_esc(title)}:</b> {_esc(', '.join(str(v) for v in vals[:8]))}")

        asadhya_html = ""
        if top_match.get("is_asadhya") or top_match.get("asadhya_note"):
            asadhya_html = (
                f"<div class='asadhya-box'><b>Sadhya–Asadhyata / Prognostic Triage:</b> "
                f"{_esc(top_match.get('asadhya_note') or 'Asadhya / Critical Triage Alert')}</div>"
            )

        rf_list = top_match.get("emergency_red_flags") or []
        rf_html = (
            f"<div class='rf-box'><b>Vyadhi-Specific Emergency Red Flags:</b> {_render_list_items(rf_list, 'None')}</div>"
            if rf_list
            else ""
        )

        primary_html = f"""
        <div class='section-hdr' style='margin-top:0;'>SECTION 01 • PRIMARY SAMHITA DIAGNOSIS MATCH</div>
        <div class='hero-box'>
          <table class='plain-table'>
            <tr>
              <td width='78%' style='vertical-align:top;'>
                <div class='hero-title'>{_esc(top_match.get('vyadhi_name'))}</div>
                <div class='hero-sanskrit'>{_esc(top_match.get('sanskrit_name'))} &nbsp;|&nbsp; Primary Citation: {_esc(top_match.get('citation'))}</div>
              </td>
              <td width='22%' style='text-align:right; vertical-align:top;'>
                <div class='score-pill'>{pct:.1f}% Match</div>
              </td>
            </tr>
          </table>
          <table class='meta-grid'>
            <tr>
              <td width='50%'><b>Pratyatma Lakshana:</b><br/>{_esc(top_match.get('pratyatma_lakshana') or 'Not specified')}</td>
              <td width='50%'><b>Pradhana Dosha / Samprapti:</b><br/>{_esc(top_match.get('pradhana_dosha') or 'Not specified')}</td>
            </tr>
          </table>
          {f"<p class='kv-line'><b>Matched Clinical Lakshanas:</b> {_esc(matched_lak)}</p>" if matched_lak else ""}
          {f"<p class='kv-line'><b>Matched Lab Markers:</b> {_esc(matched_mrk)}</p>" if matched_mrk else ""}
          {f"<p class='kv-line'><b>Classical Subtypes Summary:</b> {' &nbsp;|&nbsp; '.join(subtypes_parts)}</p>" if subtypes_parts else ""}
          {asadhya_html}
          {rf_html}
        </div>
        """

        # Tri-Samhita Grid (Section 02)
        persp = top_match.get("samhita_perspectives") or {}
        acharya_cols = [
            ("charaka", "Charaka Samhita (चरक संहिता)"),
            ("sushruta", "Sushruta Samhita (सुश्रुत संहिता)"),
            ("madhava_nidana", "Madhava Nidana (माधव निदान)"),
        ]
        tri_rows = []
        for key, label in acharya_cols:
            item = persp.get(key) or {}
            cit = item.get("citation") or "Not in current entry"
            shloka = item.get("shloka") or "Not in current entry"
            focus = item.get("clinical_focus") or "Not detailed in current corpus entry."
            tri_rows.append(
                f"<tr>"
                f"<td width='24%' style='vertical-align:top;'><b>{_esc(label)}</b><br/><span class='small-muted'>{_esc(cit)}</span></td>"
                f"<td width='36%' style='vertical-align:top;' class='shloka-cell'>{_esc(shloka)}</td>"
                f"<td width='40%' style='vertical-align:top;'>{_esc(focus)}</td>"
                f"</tr>"
            )
        tri_samhita_html = (
            "<div class='section-hdr'>SECTION 02 • TRI-SAMHITA CLASSICAL PERSPECTIVES (चरक • सुश्रुत • माधव निदान)</div>"
            "<table class='data-table'><tbody>"
            "<tr class='tbl-hdr'><th width='24%'>Acharya &amp; Citation</th><th width='36%'>Reference Shloka / Text</th><th width='40%'>Diagnostic Clinical Focus</th></tr>"
            + "".join(tri_rows)
            + "</tbody></table>"
        )

        # Workup, Bedside Pariksha & Differentials (Section 04)
        markers_rec = top_match.get("modern_markers") or []
        exams = top_match.get("examinations") or {}
        ayur_ex = exams.get("ayurvedic_ashtasthana") or []
        mod_ex = exams.get("modern_physical") or []

        diff_html = ""
        if other_matches:
            diff_rows = []
            for idx, alt in enumerate(other_matches, start=2):
                alt_pct = float(alt.get("match_percentage") or 0.0)
                alt_laks = ", ".join((alt.get("lakshanas") or [])[:4])
                diff_rows.append(
                    f"<tr>"
                    f"<td width='8%' style='text-align:center;'><b>#{idx}</b></td>"
                    f"<td width='30%'><b>{_esc(alt.get('vyadhi_name'))}</b><br/><span class='small-muted'>{_esc(alt.get('sanskrit_name'))}</span></td>"
                    f"<td width='12%'><b>{alt_pct:.1f}%</b></td>"
                    f"<td width='50%'><span class='small-muted'>{_esc(alt.get('citation'))}</span><br/>{_esc(alt_laks)}</td>"
                    f"</tr>"
                )
            diff_html = (
                "<h3>Other Ranked Differential Possibilities (#2 &amp; #3)</h3>"
                "<table class='data-table'><tbody>"
                "<tr class='tbl-hdr'><th>Rank</th><th>Vyadhi</th><th>Score</th><th>Citation &amp; Key Features</th></tr>"
                + "".join(diff_rows)
                + "</tbody></table>"
            )

        workup_html = f"""
        <div class='section-hdr' style='margin-top:0;'>SECTION 04 • DIAGNOSTIC WORKUP, BEDSIDE PARIKSHA &amp; DIFFERENTIALS</div>
        <h3>Recommended Confirmatory Lab Workup &amp; Biomarker Cutoffs</h3>
        {_render_list_items(markers_rec, 'No specific lab panel listed.')}
        <h3>Bedside Clinical Examinations (अष्टस्थान एवं आधुनिक परीक्षा)</h3>
        <table class='data-table'>
          <tbody>
            <tr class='tbl-hdr'><th width='50%'>Ayurvedic Ashtasthana Pariksha (अष्टस्थान परीक्षा)</th><th width='50%'>Modern Physical &amp; Target-Organ Exam</th></tr>
            <tr>
              <td style='vertical-align:top;'>{_render_list_items(ayur_ex, 'Not specified.')}</td>
              <td style='vertical-align:top;'>{_render_list_items(mod_ex, 'Not specified.')}</td>
            </tr>
          </tbody>
        </table>
        {diff_html}
        """
    else:
        primary_html = (
            "<div class='section-hdr' style='margin-top:0;'>EXPLORATORY DIAGNOSTIC MODE • BEYOND 15-VYADHI SAMHITA CORPUS</div>"
            "<div class='alert-amber'>"
            "<div class='alert-title'>Unmapped Clinical Presentation — Direct AyurParam Exploratory Synthesis Active</div>"
            "<div class='alert-body'>Patient symptoms did not match any verified disease inside the 15-Vyadhi corpus. Classical Samhita verses are withheld to prevent false citation; diagnostic synthesis below is generated directly under strict Zero-Chikitsa &amp; Anti-Hallucination rules.</div>"
            "</div>"
        )

    # Clinical Synthesis HTML
    summary_lines = [line.strip() for line in summary_text.splitlines() if line.strip()]
    summary_paras = "".join(f"<p style='margin:0 0 4pt 0;'>{_esc(line)}</p>" for line in summary_lines) or "<p class='muted'>No summary generated.</p>"
    env_html = "".join(
        f"<div class='env-note'><b>{_esc(en.get('title'))}:</b> {_esc(en.get('description'))}</div>"
        for en in env_notes
    )
    synth_heading = (
        f"EXPLORATORY AYURPARAM DIAGNOSIS ({_esc(synth_model)})"
        if is_exploratory
        else f"SECTION 03 • AYURPARAM CLINICAL SYNTHESIS ({_esc(synth_model)})"
    )
    synthesis_html = f"""
    <div class='section-hdr'>{synth_heading}</div>
    <div class='synth-box'>
      {summary_paras}
      {env_html}
    </div>
    """

    style_block = f"""
  <style>
  {font_rule}
  body {{
    font-family: {font_stack};
    font-size: 9pt;
    line-height: 1.38;
    color: #1e293b;
    margin: 0;
    padding: 0;
  }}
  .banner {{
    background-color: #064e3b;
    color: #ffffff;
    padding: 11pt 14pt;
    margin-bottom: 9pt;
  }}
  .banner-title {{
    font-size: 13.5pt;
    font-weight: bold;
    color: #ffffff;
    margin: 0;
  }}
  .banner-sub {{
    font-size: 8.5pt;
    color: #a7f3d0;
    margin-top: 2pt;
  }}
  .meta-bar {{
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 9pt;
    background-color: #f0fdf4;
    border: 0.75pt solid #bbf7d0;
  }}
  .meta-bar td {{
    padding: 5pt 8pt;
    font-size: 8pt;
    color: #064e3b;
    border-right: 0.5pt solid #bbf7d0;
  }}
  .section-hdr {{
    background-color: #ecfdf5;
    color: #065f46;
    font-size: 8.5pt;
    font-weight: bold;
    letter-spacing: 0.4pt;
    padding: 5pt 8pt;
    border-left: 3pt solid #059669;
    margin-top: 10pt;
    margin-bottom: 6pt;
  }}
  h3 {{
    font-size: 9pt;
    color: #0f172a;
    margin: 8pt 0 4pt 0;
  }}
  .data-table {{
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 7pt;
    font-size: 8.3pt;
  }}
  .data-table th {{
    background-color: #0f172a;
    color: #f8fafc;
    text-align: left;
    padding: 5pt 6pt;
    font-size: 8pt;
    border: 0.5pt solid #334155;
  }}
  .data-table td {{
    padding: 4.5pt 6pt;
    border: 0.5pt solid #cbd5e1;
    vertical-align: top;
  }}
  .data-table tr {{
    page-break-inside: avoid;
  }}
  .lbl {{
    width: 24%;
    font-weight: bold;
    background-color: #f8fafc;
    color: #334155;
  }}
  .val {{
    width: 76%;
    color: #0f172a;
  }}
  .alert-red {{
    background-color: #fff1f2;
    border: 1pt solid #e11d48;
    border-left: 4pt solid #be123c;
    padding: 6pt 8pt;
    margin-bottom: 6pt;
  }}
  .alert-red .alert-title {{
    font-weight: bold;
    color: #9f1239;
    font-size: 8.8pt;
  }}
  .alert-amber {{
    background-color: #fffbeb;
    border: 0.8pt solid #f59e0b;
    border-left: 3.5pt solid #d97706;
    padding: 5.5pt 8pt;
    margin-bottom: 6pt;
  }}
  .alert-amber .alert-title {{
    font-weight: bold;
    color: #92400e;
    font-size: 8.6pt;
  }}
  .alert-body {{
    font-size: 8.2pt;
    color: #1e293b;
    margin-top: 2pt;
  }}
  .alert-action {{
    font-size: 8pt;
    color: #0f172a;
    margin-top: 2.5pt;
  }}
  .alert-src {{
    font-size: 7.5pt;
    color: #64748b;
    margin-top: 2pt;
  }}
  .badge-abn {{
    color: #be123c;
    font-weight: bold;
    font-size: 7.5pt;
  }}
  .badge-ok {{
    color: #15803d;
    font-weight: bold;
    font-size: 7.5pt;
  }}
  .hero-box {{
    border: 1pt solid #059669;
    background-color: #f8fafc;
    padding: 8pt 10pt;
    margin-bottom: 7pt;
  }}
  .plain-table {{
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 5pt;
  }}
  .hero-title {{
    font-size: 11.5pt;
    font-weight: bold;
    color: #064e3b;
  }}
  .hero-sanskrit {{
    font-size: 8.5pt;
    color: #92400e;
    margin-top: 1.5pt;
  }}
  .score-pill {{
    background-color: #064e3b;
    color: #ffffff;
    font-weight: bold;
    font-size: 9pt;
    padding: 4pt 7pt;
    text-align: center;
  }}
  .meta-grid {{
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 5pt;
  }}
  .meta-grid td {{
    background-color: #ffffff;
    border: 0.5pt solid #cbd5e1;
    padding: 4.5pt 6pt;
    font-size: 8.2pt;
    vertical-align: top;
  }}
  .kv-line {{
    margin: 3.5pt 0;
    font-size: 8.2pt;
  }}
  .asadhya-box {{
    background-color: #fff7ed;
    border-left: 3pt solid #ea580c;
    padding: 4.5pt 7pt;
    font-size: 8.1pt;
    margin-top: 5pt;
  }}
  .rf-box {{
    background-color: #fef2f2;
    border-left: 3pt solid #dc2626;
    padding: 4.5pt 7pt;
    font-size: 8.1pt;
    margin-top: 5pt;
  }}
  .shloka-cell {{
    color: #78350f;
    background-color: #fffdf7;
  }}
  .small-muted {{
    font-size: 7.5pt;
    color: #64748b;
  }}
  .muted {{
    color: #64748b;
    font-size: 8pt;
  }}
  .synth-box {{
    background-color: #fffbeb;
    border: 0.8pt solid #fcd34d;
    border-left: 3.5pt solid #d97706;
    padding: 7pt 9pt;
    font-size: 8.6pt;
    color: #1e293b;
  }}
  .env-note {{
    margin-top: 5pt;
    padding-top: 4pt;
    border-top: 0.5pt solid #fde68a;
    font-size: 8pt;
    color: #78350f;
  }}
  .compact-list {{
    margin: 2pt 0 2pt 13pt;
    padding: 0;
  }}
  .compact-list li {{
    margin-bottom: 2.5pt;
    font-size: 8.1pt;
  }}
  .sign-box {{
    margin-top: 12pt;
    border: 0.75pt solid #94a3b8;
    background-color: #f8fafc;
    padding: 8pt 10pt;
    page-break-inside: avoid;
  }}
  .disclaimer {{
    margin-top: 6pt;
    font-size: 7.5pt;
    color: #475569;
    border-top: 0.5pt solid #cbd5e1;
    padding-top: 5pt;
  }}
</style>"""

    head_style = f"<!DOCTYPE html><html><head><meta charset='utf-8'/>{style_block}</head><body>"

    page1_html = f"""{head_style}
      <div class='banner'>
        <div class='banner-title'>VaidyaMitra-AI &nbsp;•&nbsp; वैद्यमित्र निदान एवं परीक्षण अभिलेख</div>
        <div class='banner-sub'>8-Step Samhita Clinical Case Sheet &amp; Diagnostic Triage Record &nbsp;|&nbsp; Zero-Chikitsa Safety Mode</div>
      </div>

      <table class='meta-bar'>
        <tr>
          <td width='34%'><b>Generated:</b> {_esc(timestamp)}</td>
          <td width='33%'><b>Triage Level:</b> {_esc(triage_level)}</td>
          <td width='33%'><b>Retrieval:</b> {_esc('Verified (>=60%)' if is_verified else verif_status)}</td>
        </tr>
      </table>

      <div class='section-hdr'>ROGI PARICHAYA &amp; 8-STEP CLINICAL INTAKE RECORD (अष्टविध रोगी परीक्षा)</div>
      <table class='data-table'>
        <tbody>
          {intake_html}
        </tbody>
      </table>

      {f"<div class='section-hdr'>RED-FLAG TRIAGE &amp; DIAGNOSTIC RULE-OUT GUARDRAILS</div>{alerts_html}" if alerts_html else ""}
      {lab_html}
    </body></html>"""

    page2_html = f"""{head_style}
      {primary_html}
      {tri_samhita_html}
      {synthesis_html}
    </body></html>"""

    signoff_block = """
      <div class='sign-box'>
        <table class='plain-table'>
          <tr>
            <td width='60%' style='font-size:8.2pt; color:#334155;'>
              <b>Clinician Assessment / Final Diagnosis Notes:</b><br/><br/>
              ____________________________________________________________
            </td>
            <td width='40%' style='font-size:8.2pt; color:#334155; text-align:right;'>
              <b>Vaidya Signature &amp; Reg. No.:</b><br/><br/>
              _______________________________
            </td>
          </tr>
        </table>
        <div class='disclaimer'>
          <b>Final decision is YOURS, Vaidya.</b> Clinical Safety Notice: This document is generated in <b>Zero-Chikitsa Safety Mode</b> for diagnostic reference, bedside Pariksha checklists, classical Samhita traceability, and red-flag triage support only. It does NOT recommend Aushadhi, formulations, dosages, Panchakarma, or Pathya-Apathya.
        </div>
      </div>
    """

    page3_html = f"""{head_style}
      {workup_html}
      {signoff_block}
    </body></html>"""

    if not top_match or is_exploratory:
        return [page1_html, f"{head_style}{primary_html}{synthesis_html}{signoff_block}</body></html>"]

    return [page1_html, page2_html, page3_html]


def build_safe_pdf_filename(payload: dict[str, Any]) -> str:
    """Build a clean, filesystem-safe filename for the downloadable patient record."""
    case_sheet = payload.get("case_sheet") or {}
    patient = payload.get("patient") or {}
    demo = case_sheet.get("demographics") or {}
    raw_name = (demo.get("name") or patient.get("name") or "Patient").strip()
    safe_name = re.sub(r"[^A-Za-z0-9]+", "_", raw_name).strip("_") or "Patient"

    matches = (payload.get("retrieval") or {}).get("matches") or (payload.get("rag_result") or {}).get("top_matches") or []
    vyadhi_slug = ""
    if matches:
        top_raw = (matches[0].get("vyadhi_name") or "").split("(")[0].strip()
        vyadhi_slug = "_" + (re.sub(r"[^A-Za-z0-9]+", "_", top_raw).strip("_") or "Case")

    date_slug = datetime.datetime.now().strftime("%Y%m%d")
    return f"VaidyaMitra_{safe_name}{vyadhi_slug}_{date_slug}.pdf"


def generate_clinical_record_pdf(payload: dict[str, Any]) -> bytes:
    """Render a full multi-page A4 structured clinical record PDF and return compact PDF bytes."""
    font_dir, font_file = _find_unicode_font()
    section_pages = _render_html_pages(payload, font_filename=font_file)

    archive = pymupdf.Archive(font_dir) if font_dir else None
    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    a4 = pymupdf.Rect(0, 0, 595, 842)
    content_rect = pymupdf.Rect(30, 28, 565, 804)

    for html_str in section_pages:
        story = pymupdf.Story(html=html_str, archive=archive)
        more = True
        while more:
            more, _ = story.place(content_rect)
            dev = writer.begin_page(a4)
            story.draw(dev)
            writer.end_page()

    writer.close()

    doc = pymupdf.open("pdf", buf.getvalue())
    total_pages = len(doc)
    for idx, page in enumerate(doc, start=1):
        footer = f"VaidyaMitra-AI Clinical Case Record (Zero-Chikitsa CDSS)   |   Page {idx} of {total_pages}"
        page.insert_text(
            pymupdf.Point(32, 824),
            footer,
            fontsize=7.5,
            fontname="helv",
            color=(0.38, 0.45, 0.55),
        )

    doc.subset_fonts()
    pdf_bytes = doc.tobytes(garbage=4, deflate=True)
    doc.close()
    return pdf_bytes
