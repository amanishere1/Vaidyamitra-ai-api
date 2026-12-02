"""
test_hybrid.py — Comprehensive verification script for VaidyaMitra Hybrid Search
Confirms:
  1. Querying Amavata returns vyadhi_001 with samhita_perspectives & examinations.
  2. Querying Visarpa returns vyadhi_002 with is_asadhya=True & emergency_red_flags.
  3. Querying Prameha returns vyadhi_011 with subtypes_summary, exams & emergency_red_flags.
  4. Chikitsa and Pathya-Apathya are NOT in VyadhiResult.to_dict() output.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from rag_engine import HybridSearchEngine


def verify_metadata_fields(res):
    """Ensure all Diagnosis, Examination & Triage fields are present and Chikitsa/Pathya removed."""
    required_fields = [
        "id", "vyadhi_name", "sanskrit_name", "pratyatma_lakshana", "pradhana_dosha",
        "samhita_perspectives", "lakshanas", "subtypes_summary", "modern_markers",
        "examinations", "is_asadhya", "asadhya_note", "emergency_red_flags",
        "citation", "match_percentage"
    ]
    d = res.to_dict()
    for fld in required_fields:
        assert fld in d, f"Missing key '{fld}' in VyadhiResult.to_dict()"
        assert d[fld] is not None, f"Key '{fld}' is None"

    for key in ("charaka", "sushruta", "madhava_nidana"):
        assert key in d["samhita_perspectives"], f"Missing Samhita perspective '{key}'"

    assert "chikitsa" not in d, "chikitsa must be removed from output"
    assert "pathya" not in d, "pathya must be removed from output"
    assert "apathya" not in d, "apathya must be removed from output"


def run_tests():
    print("=" * 70)
    print("   VaidyaMitra Diagnostic & Triage Hybrid Search Verification")
    print("=" * 70)

    engine = HybridSearchEngine()

    # ── Test 1: Amavata ───────────────────────────────────────────────────────
    query_1 = "joint pain, morning stiffness, elevated CRP"
    print(f"\n[TEST 1] Query: \"{query_1}\"")
    results_1 = engine.search(query_1, top_k=3)
    assert len(results_1) > 0
    top_1 = results_1[0]
    verify_metadata_fields(top_1)
    assert "amavata" in top_1.vyadhi_name.lower(), f"Expected Amavata, got '{top_1.vyadhi_name}'"
    assert top_1.samhita_perspectives["charaka"]["available"] is True
    assert top_1.samhita_perspectives["madhava_nidana"]["available"] is True
    assert top_1.match_percentage > 50.0
    print(f"  >>> PASS: {top_1.vyadhi_name} ({top_1.match_percentage:.1f}%) with 3-Samhita perspectives.")

    # ── Test 2: Visarpa ───────────────────────────────────────────────────────
    query_2 = "rapid spreading erythematous burning blisters on skin, high fever, Diptangaravakirnavat, visarpa"
    print(f"\n[TEST 2] Query: \"{query_2}\"")
    results_2 = engine.search(query_2, top_k=3)
    assert len(results_2) > 0
    top_2 = results_2[0]
    verify_metadata_fields(top_2)
    assert "visarpa" in top_2.vyadhi_name.lower(), f"Expected Visarpa, got '{top_2.vyadhi_name}'"
    assert top_2.is_asadhya is True
    assert len(top_2.emergency_red_flags) > 0
    print(f"  >>> PASS: {top_2.vyadhi_name} ({top_2.match_percentage:.1f}%) with Asadhya & Red Flags.")

    # ── Test 3: Prameha (vyadhi_011) ──────────────────────────────────────────
    query_3 = "Prabhuta Avila Mutrata excessive turbid urination polyuria polydipsia HbA1c 8.5%"
    print(f"\n[TEST 3] Query: \"{query_3}\"")
    results_3 = engine.search(query_3, top_k=3)
    assert len(results_3) > 0
    top_3 = results_3[0]
    verify_metadata_fields(top_3)
    assert top_3.id == "vyadhi_011", f"Expected vyadhi_011, got '{top_3.id}'"
    assert "prameha" in top_3.vyadhi_name.lower()
    assert top_3.samhita_perspectives["charaka"]["available"] is True
    assert top_3.samhita_perspectives["sushruta"]["available"] is True
    assert top_3.samhita_perspectives["madhava_nidana"]["available"] is False  # tests graceful partial perspective!
    assert len(top_3.examinations.get("ayurvedic_ashtasthana", [])) > 0
    assert len(top_3.emergency_red_flags) > 0
    print(f"  >>> PASS: {top_3.vyadhi_name} ({top_3.match_percentage:.1f}%) retrieved cleanly!")

    print("\n" + "=" * 70)
    print("🎉 ALL HYBRID SEARCH TESTS PASSED: New Triage CDSS Schema Verified!")
    print("=" * 70)


if __name__ == "__main__":
    run_tests()
