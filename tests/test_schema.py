"""
Unit tests for schema.py — scoring thresholds and evidence types.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from schema import compute_verdict, Evidence, Finding, ANALYZER_VERSION


class TestComputeVerdict:
    def test_zero_score_is_authentic(self):
        verdict, conf = compute_verdict(0.0)
        assert verdict == "authentic"
        assert conf == 0

    def test_low_score_authentic(self):
        verdict, conf = compute_verdict(0.20)
        assert verdict == "authentic"
        assert conf == 20

    def test_boundary_uncertain(self):
        verdict, conf = compute_verdict(0.30)
        assert verdict == "uncertain"

    def test_mid_uncertain(self):
        verdict, conf = compute_verdict(0.45)
        assert verdict == "uncertain"
        assert conf == 45

    def test_tampered_threshold(self):
        verdict, conf = compute_verdict(0.55)
        assert verdict == "tampered"

    def test_tampered_capped_at_88(self):
        verdict, conf = compute_verdict(0.99)
        assert verdict == "tampered"
        assert conf == 88

    def test_tampered_at_exact_cap(self):
        verdict, conf = compute_verdict(1.0)
        assert verdict == "tampered"
        assert conf == 88

    def test_score_above_1_clamped(self):
        verdict, conf = compute_verdict(2.5)
        assert verdict == "tampered"
        assert conf == 88

    def test_authentic_score_29(self):
        verdict, conf = compute_verdict(0.29)
        assert verdict == "authentic"
        assert conf == 29   # round(0.29 * 100) = 29


class TestEvidence:
    def test_to_dict_roundtrip(self):
        ev = Evidence(
            method="Test method",
            signal="test signal",
            normalized_score=0.25,
            confidence_contribution=0.25,
            limitations=["limitation 1"],
            metadata={"key": "value"},
        )
        d = ev.to_dict()
        assert d["method"] == "Test method"
        assert d["signal"] == "test signal"
        assert d["normalized_score"] == 0.25
        assert d["confidence_contribution"] == 0.25
        assert d["limitations"] == ["limitation 1"]
        assert d["metadata"] == {"key": "value"}

    def test_score_rounded_to_4dp(self):
        ev = Evidence("m", "s", 0.12345678, 0.12345678)
        d = ev.to_dict()
        assert d["normalized_score"] == 0.1235
        assert d["confidence_contribution"] == 0.1235


class TestFinding:
    def test_to_dict_no_annotation(self):
        f = Finding(
            id=1, severity="medium",
            title="Test finding", description="desc",
            meta=["TAG"],
        )
        d = f.to_dict()
        assert d["id"] == 1
        assert d["severity"] == "medium"
        assert "annotation" not in d
        assert d["evidence"] == []

    def test_to_dict_with_annotation(self):
        f = Finding(
            id=2, severity="high",
            title="Font", description="desc",
            meta=[],
            annotation={"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.04},
        )
        d = f.to_dict()
        assert d["annotation"] == {"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.04}

    def test_evidence_serialized(self):
        ev = Evidence("m", "s", 0.10, 0.10)
        f = Finding(id=1, severity="low", title="T", description="d",
                    meta=[], evidence=[ev])
        d = f.to_dict()
        assert len(d["evidence"]) == 1
        assert d["evidence"][0]["method"] == "m"


class TestVersion:
    def test_version_format(self):
        parts = ANALYZER_VERSION.split(".")
        assert len(parts) == 3
        assert all(p.isdigit() for p in parts)
