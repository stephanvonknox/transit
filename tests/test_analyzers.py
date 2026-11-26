"""
Integration tests for the three file analyzers.
Generates minimal synthetic fixtures in memory and verifies:
  - clean files return authentic/uncertain (never false tampered)
  - response contract shape is correct
  - limitations list is populated
  - analyzer_version is present
"""
import io
import os
import sys
import tempfile
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from schema import ANALYZER_VERSION


# ── Helpers ───────────────────────────────────────────────────────────────────

def _clean_png(tmpdir: str) -> str:
    """Minimal 100×100 solid-color PNG — no EXIF, no editing software."""
    img = Image.new("RGB", (100, 100), (200, 210, 215))
    path = os.path.join(tmpdir, "clean.png")
    img.save(path, "PNG")
    return path


def _clean_jpeg(tmpdir: str) -> str:
    """Minimal 200×200 JPEG saved at Q=95 — uniform color, no metadata."""
    img = Image.new("RGB", (200, 200), (180, 190, 200))
    path = os.path.join(tmpdir, "clean.jpg")
    img.save(path, "JPEG", quality=95)
    return path


def _clean_pdf(tmpdir: str) -> str:
    """Minimal valid PDF with a single page and one text line."""
    content = b"""%PDF-1.4
1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj
2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj
3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj
4 0 obj<</Length 44>>stream
BT /F1 12 Tf 100 700 Td (Clean document.) Tj ET
endstream
endobj
5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj
xref
0 6
0000000000 65535 f\r
0000000009 00000 n\r
0000000058 00000 n\r
0000000115 00000 n\r
0000000274 00000 n\r
0000000370 00000 n\r
trailer<</Size 6/Root 1 0 R>>
startxref
451
%%EOF
"""
    path = os.path.join(tmpdir, "clean.pdf")
    Path(path).write_bytes(content)
    return path


def _clean_docx(tmpdir: str) -> str:
    """Minimal DOCX with a single paragraph, no track changes, same author."""
    from docx import Document as DocxDoc
    doc = DocxDoc()
    doc.core_properties.author = "Alice"
    doc.core_properties.last_modified_by = "Alice"
    doc.add_paragraph("This is a clean document.")
    path = os.path.join(tmpdir, "clean.docx")
    doc.save(path)
    return path


def _assert_contract(result: dict) -> None:
    """Verify the common response contract shape."""
    required = [
        "verdict", "confidence", "metrics", "findings", "annotations",
        "limitations", "analyzer_version", "page_aspect",
    ]
    for key in required:
        assert key in result, f"Missing key: {key}"

    assert result["verdict"] in ("authentic", "uncertain", "tampered")
    # Ensemble mode may report up to 96; single-tool mode caps at 88.
    assert 0 <= result["confidence"] <= 96
    assert isinstance(result["findings"], list)
    assert isinstance(result["annotations"], list)
    assert isinstance(result["limitations"], list)
    assert len(result["limitations"]) > 0
    # Accept both "3.0.0" (ensemble) and ANALYZER_VERSION for backwards compat.
    assert result["analyzer_version"].startswith(ANALYZER_VERSION.split(".")[0])

    metrics = result["metrics"]
    for mk in ("pixel_anomalies", "font_shifts", "metadata_flags", "compression_layers"):
        assert mk in metrics


# ── Image tests ───────────────────────────────────────────────────────────────

class TestImageAnalyzer:
    def test_clean_png_not_tampered(self, tmp_path):
        from analyze_image import analyze_image
        path = _clean_png(str(tmp_path))
        result = analyze_image(path, str(tmp_path))
        _assert_contract(result)
        assert result["verdict"] != "tampered", (
            f"Clean PNG incorrectly flagged as tampered (confidence={result['confidence']})"
        )

    def test_clean_jpeg_not_tampered(self, tmp_path):
        from analyze_image import analyze_image
        path = _clean_jpeg(str(tmp_path))
        result = analyze_image(path, str(tmp_path))
        _assert_contract(result)
        assert result["verdict"] != "tampered", (
            f"Clean JPEG incorrectly flagged as tampered (confidence={result['confidence']})"
        )

    def test_output_image_created(self, tmp_path):
        from analyze_image import analyze_image
        path = _clean_png(str(tmp_path))
        result = analyze_image(path, str(tmp_path))
        assert result.get("page_image_filename") is not None
        out = Path(str(tmp_path)) / result["page_image_filename"]
        assert out.exists(), "Expected output PNG was not created"

    def test_findings_have_evidence(self, tmp_path):
        from analyze_image import analyze_image
        path = _clean_png(str(tmp_path))
        result = analyze_image(path, str(tmp_path))
        for finding in result["findings"]:
            assert "evidence" in finding, f"Finding missing 'evidence': {finding['title']}"
            assert isinstance(finding["evidence"], list)

    def test_confidence_capped(self, tmp_path):
        from analyze_image import analyze_image
        path = _clean_jpeg(str(tmp_path))
        result = analyze_image(path, str(tmp_path))
        # Ensemble cap is 96; single-tool cap is 88.
        assert result["confidence"] <= 96


# ── PDF tests ─────────────────────────────────────────────────────────────────

class TestPDFAnalyzer:
    def test_clean_pdf_not_tampered(self, tmp_path):
        from analyze_pdf import analyze_pdf
        path = _clean_pdf(str(tmp_path))
        result = analyze_pdf(path, str(tmp_path))
        _assert_contract(result)
        assert result["verdict"] != "tampered", (
            f"Clean PDF incorrectly flagged as tampered (confidence={result['confidence']})"
        )

    def test_output_image_created(self, tmp_path):
        from analyze_pdf import analyze_pdf
        path = _clean_pdf(str(tmp_path))
        result = analyze_pdf(path, str(tmp_path))
        if result.get("page_image_filename"):
            out = Path(str(tmp_path)) / result["page_image_filename"]
            assert out.exists()

    def test_limitations_populated(self, tmp_path):
        from analyze_pdf import analyze_pdf
        path = _clean_pdf(str(tmp_path))
        result = analyze_pdf(path, str(tmp_path))
        assert len(result["limitations"]) >= 3

    def test_findings_safe_language(self, tmp_path):
        from analyze_pdf import analyze_pdf
        path = _clean_pdf(str(tmp_path))
        result = analyze_pdf(path, str(tmp_path))
        for f in result["findings"]:
            desc = f.get("description", "").lower()
            # Must not use definitive language
            assert "was overlaid" not in desc
            assert "definitely" not in desc
            assert "proves" not in desc


# ── DOCX tests ────────────────────────────────────────────────────────────────

class TestDocxAnalyzer:
    def test_clean_docx_not_tampered(self, tmp_path):
        pytest.importorskip("docx")
        from analyze_docx import analyze_docx
        path = _clean_docx(str(tmp_path))
        result = analyze_docx(path, str(tmp_path))
        _assert_contract(result)
        assert result["verdict"] != "tampered", (
            f"Clean DOCX incorrectly flagged as tampered (confidence={result['confidence']})"
        )

    def test_same_author_no_mismatch_finding(self, tmp_path):
        pytest.importorskip("docx")
        from analyze_docx import analyze_docx
        path = _clean_docx(str(tmp_path))
        result = analyze_docx(path, str(tmp_path))
        mismatch_findings = [
            f for f in result["findings"] if "mismatch" in f["title"].lower()
        ]
        assert len(mismatch_findings) == 0

    def test_output_thumbnail_created(self, tmp_path):
        pytest.importorskip("docx")
        from analyze_docx import analyze_docx
        path = _clean_docx(str(tmp_path))
        result = analyze_docx(path, str(tmp_path))
        if result.get("page_image_filename"):
            out = Path(str(tmp_path)) / result["page_image_filename"]
            assert out.exists()

    def test_limitations_populated(self, tmp_path):
        pytest.importorskip("docx")
        from analyze_docx import analyze_docx
        path = _clean_docx(str(tmp_path))
        result = analyze_docx(path, str(tmp_path))
        assert len(result["limitations"]) >= 3


# ── Report tests ──────────────────────────────────────────────────────────────

class TestReportGenerator:
    def _sample_result(self) -> dict:
        return {
            "id": "abc123",
            "filename": "test.pdf",
            "file_size": 1024,
            "file_hash": "a" * 64,
            "analyzer_version": ANALYZER_VERSION,
            "verdict": "uncertain",
            "confidence": 42,
            "metrics": {
                "pixel_anomalies": 0, "font_shifts": 1,
                "metadata_flags": 1, "compression_layers": 0,
            },
            "findings": [{
                "id": 1, "severity": "medium",
                "title": "Test finding", "description": "Test description.",
                "meta": ["TEST"],
                "evidence": [{
                    "method": "Test method", "signal": "test signal",
                    "normalized_score": 0.10, "confidence_contribution": 0.10,
                    "limitations": ["lim1"], "metadata": {},
                }],
            }],
            "limitations": ["Limitation one.", "Limitation two."],
        }

    def test_report_contains_hash(self):
        from report import generate_report
        r = generate_report(self._sample_result())
        assert "a" * 16 in r

    def test_report_contains_disclaimer(self):
        from report import generate_report
        r = generate_report(self._sample_result())
        assert "LEGAL DISCLAIMER" in r
        assert "not admissible" in r.lower()

    def test_report_contains_limitations(self):
        from report import generate_report
        r = generate_report(self._sample_result())
        assert "Limitation one." in r
        assert "Limitation two." in r

    def test_report_contains_version(self):
        from report import generate_report
        r = generate_report(self._sample_result())
        assert ANALYZER_VERSION in r

    def test_report_contains_evidence_method(self):
        from report import generate_report
        r = generate_report(self._sample_result())
        assert "Test method" in r
