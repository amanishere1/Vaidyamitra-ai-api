"""
test_hybrid.py — Comprehensive verification script for VaidyaMitra Hybrid Search
Confirms that:
  1. Querying "joint pain, morning stiffness, elevated CRP" returns Amavata with its exact Shloka citation.
  2. Querying "burning blisters on skin, high fever" returns Visarpa with its exact Shloka citation.
  3. All metadata fields (id, vyadhi_name, sanskrit_name, samhita, sthana, adhyaya, shloka_no,
     shloka_text, lakshanas, modern_markers, chikitsa, pathya, apathya, is_asadhya, asadhya_note)
     are present and populated.
  4. Normalized match percentages are computed and formatted.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

from rag_engine import HybridSearchEngine


def verify_metadata_fields(res):
    """Ensure all required metadata fields are present."""
    required_fields = [
        "id", "vyadhi_name", "sanskrit_name", "samhita", "sthana",
        "adhyaya", "shloka_no", "shloka_text", "lakshanas", "modern_markers",
        "chikitsa", "pathya", "apathya", "is_asadhya", "asadhya_note",
        "citation", "match_percentage"
    ]
    for field in required_fields:
        assert hasattr(res, field), f"Missing attribute '{field}' on VyadhiResult"
        val = getattr(res, field)
        assert val is not None, f"Attribute '{field}' is None"


def run_tests():
    print("=" * 70)
    print("         VaidyaMitra Hybrid Search Verification Suite")
    print("=" * 70)

    engine = HybridSearchEngine()

    # ── Test 1: Amavata ───────────────────────────────────────────────────────
    query_1 = "joint pain, morning stiffness, elevated CRP"
    print(f"\n[TEST 1] Query: \"{query_1}\"")
    results_1 = engine.search(query_1, top_k=3)

    assert len(results_1) > 0, "No results returned for Test 1"
    top_1 = results_1[0]

    print(f"  Top Match         : {top_1.vyadhi_name} ({top_1.sanskrit_name})")
    print(f"  Match Percentage  : {top_1.match_percentage:.1f}%")
    print(f"  Citation          : {top_1.citation}")
    print(f"  Exact Shloka      : {top_1.shloka_text}")
    print(f"  Vector Score      : {top_1.vector_score:.4f}")
    print(f"  BM25 Score        : {top_1.bm25_score:.4f}")

    verify_metadata_fields(top_1)

    assert "amavata" in top_1.vyadhi_name.lower(), (
        f"Test 1 Failed: Expected Amavata as top result, got '{top_1.vyadhi_name}'"
    )
    assert "madhava nidana" in top_1.citation.lower(), (
        f"Test 1 Failed: Expected Madhava Nidana citation, got '{top_1.citation}'"
    )
    assert "अङ्गमर्दोऽरुचिस्तृष्णा" in top_1.shloka_text, (
        f"Test 1 Failed: Expected exact classical Shloka text, got '{top_1.shloka_text}'"
    )
    assert top_1.match_percentage > 50.0, (
        f"Test 1 Failed: Expected match percentage > 50%, got {top_1.match_percentage}%"
    )
    print("  >>> PASS: Amavata identified with exact Shloka citation and metadata.")

    # ── Test 2: Visarpa ───────────────────────────────────────────────────────
    query_2 = "burning blisters on skin, high fever"
    print(f"\n[TEST 2] Query: \"{query_2}\"")
    results_2 = engine.search(query_2, top_k=3)

    assert len(results_2) > 0, "No results returned for Test 2"
    top_2 = results_2[0]

    print(f"  Top Match         : {top_2.vyadhi_name} ({top_2.sanskrit_name})")
    print(f"  Match Percentage  : {top_2.match_percentage:.1f}%")
    print(f"  Citation          : {top_2.citation}")
    print(f"  Exact Shloka      : {top_2.shloka_text}")
    print(f"  Is Asadhya        : {top_2.is_asadhya}")
    print(f"  Asadhya Note      : {top_2.asadhya_note}")
    print(f"  Vector Score      : {top_2.vector_score:.4f}")
    print(f"  BM25 Score        : {top_2.bm25_score:.4f}")

    verify_metadata_fields(top_2)

    assert "visarpa" in top_2.vyadhi_name.lower(), (
        f"Test 2 Failed: Expected Visarpa as top result, got '{top_2.vyadhi_name}'"
    )
    assert ("madhava nidana" in top_2.citation.lower() or "charaka" in top_2.citation.lower()), (
        f"Test 2 Failed: Expected Madhava Nidana / Charaka citation, got '{top_2.citation}'"
    )
    assert "तत्र वातात् स वीसर्पो" in top_2.shloka_text, (
        f"Test 2 Failed: Expected exact classical Shloka text, got '{top_2.shloka_text}'"
    )
    assert top_2.is_asadhya is True, (
        f"Test 2 Failed: Visarpa should have is_asadhya=True"
    )
    assert len(top_2.asadhya_note) > 0, (
        f"Test 2 Failed: Expected asadhya_note to be populated"
    )
    assert top_2.match_percentage > 50.0, (
        f"Test 2 Failed: Expected match percentage > 50%, got {top_2.match_percentage}%"
    )
    print("  >>> PASS: Visarpa identified with exact Shloka citation, Asadhya note, and metadata.")

    print("\n" + "=" * 70)
    print("🎉 ALL TESTS PASSED: Both queries returned exact Vyadhi + Shloka citations!")
    print("=" * 70)


if __name__ == "__main__":
    run_tests()
