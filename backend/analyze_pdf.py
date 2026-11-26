"""
PDF forensic analyzer — Veritas v2.

Evidence-based approach: every finding carries method, signal, score,
and limitations so reviewers can evaluate the strength of each signal
independently. Language is conservative; we never assert certainty.
"""
from __future__ import annotations

import os
import re
from uuid import uuid4

try:
    import fitz   # PyMuPDF
    HAS_FITZ = True
except ImportError:
    HAS_FITZ = False

from schema import (
    ANALYZER_VERSION, ANALYZER_LIMITATIONS,
    Evidence, Finding, compute_verdict,
)

# ── Known online-editor toolchain fingerprints ────────────────────────────────
_ONLINE_EDITORS: list[str] = [
    "ilovepdf", "smallpdf", "pdf24", "sejda", "pdfcandy",
    "adobe acrobat online", "docfly", "pdfescape", "pdfpro",
]

# ── Deterministic scoring weights ─────────────────────────────────────────────
# All values are raw score contributions (0.0–1.0 range).
# Calibrated so that a single weak signal → uncertain, strong cluster → tampered.
_W = {
    "meta_date_regression":       0.12,
    "meta_online_editor":         0.28,
    "meta_producer_mismatch":     0.18,
    "meta_multi_version":         0.10,
    "xref_incremental":           0.12,   # per revision, capped at 0.24
    "font_isolated_suspect":      0.22,   # isolated span in a suspect family
    "font_isolated_other":        0.12,   # isolated span in any other family
    "sig_field_unsigned":         0.10,
}


# ── Date parsing ──────────────────────────────────────────────────────────────

def _parse_pdf_date(date_str: str) -> tuple[int, int, int] | None:
    """Parse PDF date D:YYYYMMDDHHmmSS → (year, month, day) or None."""
    if not date_str:
        return None
    m = re.search(r"D:(\d{4})(\d{2})(\d{2})", date_str)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _date_sortable(t: tuple[int, int, int] | None) -> int:
    return t[0] * 10000 + t[1] * 100 + t[2] if t else 0


def _date_str(t: tuple[int, int, int] | None) -> str:
    return f"{t[0]}-{t[1]:02d}-{t[2]:02d}" if t else "unknown"


# ── Font normalization ────────────────────────────────────────────────────────

_FONT_SUFFIXES = [
    "-bold", "-italic", "-bolditalic", "-regular", "-mt", "-roman",
    "ps", "mt", "bd", "it", "-narrow", "-light", "-medium", "-heavy",
]
_SUSPECT_FAMILIES = frozenset(["timesnewroman", "courier", "couriernew", "symbol"])


def _font_family(font_name: str) -> str:
    name = font_name.lower()
    for sfx in _FONT_SUFFIXES:
        name = name.replace(sfx, "")
    return name.strip("-+, ")


# ── Cross-reference revision counting ─────────────────────────────────────────

def _count_xref_revisions(raw: bytes) -> int:
    """Number of incremental updates = startxref occurrences minus 1."""
    return max(0, len(re.findall(rb"startxref", raw)) - 1)


# ── Main analyzer ─────────────────────────────────────────────────────────────

def analyze_pdf(file_path: str, outputs_dir: str) -> dict:
    if not HAS_FITZ:
        return _fallback_result()

    findings: list[Finding] = []
    finding_id = 1
    total_score = 0.0
    xref_updates = 0

    raw_bytes = open(file_path, "rb").read()
    raw_header = raw_bytes[:2048].decode("latin-1", errors="ignore")

    doc = fitz.open(file_path)
    try:
        meta = doc.metadata or {}
        page = doc[0]
        page_rect = page.rect

        # ── 1. Metadata timeline ─────────────────────────────────────────────
        created  = _parse_pdf_date(meta.get("creationDate", ""))
        modified = _parse_pdf_date(meta.get("modDate", ""))
        producer = (meta.get("producer") or "").strip()
        creator  = (meta.get("creator") or "").strip()
        combined = (producer + " " + creator).lower()

        meta_score = 0.0
        meta_issues: list[str] = []
        meta_evidence: list[Evidence] = []
        meta_tags: list[str] = ["METADATA"]

        if created and modified and _date_sortable(modified) > _date_sortable(created):
            c_str, m_str = _date_str(created), _date_str(modified)
            meta_score += _W["meta_date_regression"]
            meta_issues.append(f"Creation date {c_str} precedes last modification {m_str}")
            meta_tags.append("DATE REGRESSION")
            meta_evidence.append(Evidence(
                method="PDF metadata timestamp comparison",
                signal=f"creationDate={c_str}, modDate={m_str}",
                normalized_score=_W["meta_date_regression"],
                confidence_contribution=_W["meta_date_regression"],
                limitations=[
                    "Modification date updates automatically in many legitimate workflows (e-signing, printing to PDF).",
                    "The date fields can be set to any value by any PDF library.",
                ],
                metadata={"created": c_str, "modified": m_str},
            ))

        online_hit = next((e for e in _ONLINE_EDITORS if e in combined), None)
        if online_hit:
            meta_score += _W["meta_online_editor"]
            meta_issues.append(f"Online editor toolchain detected: '{online_hit}'")
            meta_tags.append("ONLINE EDITOR")
            meta_evidence.append(Evidence(
                method="Producer/Creator string fingerprinting",
                signal=f"'{online_hit}' matched in combined producer+creator fields",
                normalized_score=_W["meta_online_editor"],
                confidence_contribution=_W["meta_online_editor"],
                limitations=[
                    "Online PDF tools are routinely used for legitimate tasks such as merging, compressing, or converting documents.",
                    "This signal alone does not establish fraudulent intent.",
                ],
                metadata={"producer": producer, "creator": creator, "matched": online_hit},
            ))

        prod_tok = producer.split()
        cre_tok  = creator.split()
        if prod_tok and cre_tok and prod_tok[0].lower() != cre_tok[0].lower():
            meta_score += _W["meta_producer_mismatch"]
            meta_issues.append(f"Producer '{producer}' and creator '{creator}' originate from different toolchains")
            meta_tags.append("PRODUCER MISMATCH")
            meta_evidence.append(Evidence(
                method="Producer/Creator toolchain comparison",
                signal="first token mismatch between producer and creator fields",
                normalized_score=_W["meta_producer_mismatch"],
                confidence_contribution=_W["meta_producer_mismatch"],
                limitations=[
                    "Documents routinely pass through multiple applications (e.g., Word → PDF printer → signing service).",
                ],
                metadata={"producer": producer, "creator": creator},
            ))

        pdf_versions = re.findall(r"%PDF-\d+\.\d+", raw_header)
        if len(pdf_versions) > 1:
            meta_score += _W["meta_multi_version"]
            meta_issues.append(
                f"Multiple PDF version markers found ({', '.join(pdf_versions[:4])}), "
                "indicating the file was processed after initial creation"
            )
            meta_tags.append("MULTI-VERSION")
            meta_evidence.append(Evidence(
                method="PDF header version marker scan",
                signal=f"{len(pdf_versions)} version markers in first 2 KB",
                normalized_score=_W["meta_multi_version"],
                confidence_contribution=_W["meta_multi_version"],
                limitations=["Re-saving a PDF updates the version marker and is part of normal workflows."],
                metadata={"versions_found": pdf_versions[:6]},
            ))

        xref_updates = _count_xref_revisions(raw_bytes)
        if xref_updates >= 2:
            contrib = min(xref_updates * _W["xref_incremental"], 0.24)
            meta_score += contrib
            meta_issues.append(
                f"{xref_updates} incremental cross-reference revision(s) detected; "
                "the document was amended after initial creation"
            )
            meta_tags.append(f"XREF REVISIONS: {xref_updates}")
            meta_evidence.append(Evidence(
                method="Cross-reference table revision counting",
                signal=f"{xref_updates} additional startxref entries beyond the original",
                normalized_score=round(contrib, 4),
                confidence_contribution=round(contrib, 4),
                limitations=[
                    "Incremental updates are the standard PDF mechanism for annotations, form filling, and digital signatures.",
                    "A high revision count is expected in heavily annotated or e-signed documents.",
                ],
                metadata={"xref_updates": xref_updates},
            ))

        if meta_score > 0 and meta_issues:
            contribution = min(meta_score, 0.50)
            total_score += contribution
            sev = "high" if meta_score >= 0.30 else "medium"
            findings.append(Finding(
                id=finding_id,
                severity=sev,
                title="Metadata anomalies",
                description=(
                    "The document's embedded metadata contains signals consistent with "
                    "post-creation processing. " + " ".join(meta_issues) + ". "
                    "These signals are indicative but not individually conclusive; "
                    "manual expert review is recommended before drawing legal conclusions."
                ),
                meta=meta_tags,
                evidence=meta_evidence,
            ))
            finding_id += 1

        # ── 2. Font distribution analysis ────────────────────────────────────
        text_dict = page.get_text("dict")
        spans_by_family: dict[str, list] = {}

        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    txt = span.get("text", "").strip()
                    if not txt or len(txt) < 2:
                        continue
                    fam = _font_family(span.get("font", ""))
                    if not fam:
                        continue
                    spans_by_family.setdefault(fam, []).append(span)

        font_shifts = 0
        if len(spans_by_family) > 1:
            majority_fam = max(spans_by_family, key=lambda k: len(spans_by_family[k]))
            total_spans = sum(len(v) for v in spans_by_family.values())

            for fam, spans in spans_by_family.items():
                if fam == majority_fam:
                    continue
                coverage = len(spans) / max(total_spans, 1)
                # Only flag isolated occurrences (≤ 8% of all spans) — clusters are
                # likely intentional design choices (headings, captions).
                if coverage > 0.08:
                    continue

                is_suspect = fam in _SUSPECT_FAMILIES
                w = _W["font_isolated_suspect"] if is_suspect else _W["font_isolated_other"]

                for span in spans[:3]:   # annotate up to 3 spans per family
                    font_shifts += 1
                    bbox = span["bbox"]
                    pw, ph = page_rect.width, page_rect.height
                    x = max(0.0, bbox[0] / pw)
                    y = max(0.0, bbox[1] / ph)
                    sw = max(0.01, min((bbox[2] - bbox[0]) / pw, 1.0 - x))
                    sh = max(0.01, min((bbox[3] - bbox[1]) / ph, 1.0 - y))
                    pad = 0.005
                    x = max(0.0, x - pad)
                    y = max(0.0, y - pad)
                    sw = min(1.0 - x, sw + pad * 2)
                    sh = min(1.0 - y, sh + pad * 2)

                    text_preview = span.get("text", "")[:40]
                    total_score += w
                    sev = "high" if is_suspect else "medium"

                    findings.append(Finding(
                        id=finding_id,
                        severity=sev,
                        title="Isolated font substitution",
                        description=(
                            f'The text "{text_preview}" is rendered in font family "{fam}", '
                            f'while the document body predominantly uses "{majority_fam}" '
                            f"({len(spans_by_family[majority_fam])} spans, "
                            f"{len(spans_by_family[fam])} in this family, "
                            f"{coverage*100:.1f}% of text). "
                            "An isolated minority font at this coverage is consistent with "
                            "content substituted after the original document was generated. "
                            "Manual review is required to confirm."
                        ),
                        meta=[
                            f"FONT: {span.get('font', '')}",
                            f"MAJORITY: {majority_fam.upper()}",
                            f"MINORITY COVERAGE: {coverage*100:.1f}%",
                            f"SPANS IN FAMILY: {len(spans_by_family[fam])}",
                        ],
                        evidence=[Evidence(
                            method="Font family distribution analysis — first page",
                            signal=f"isolated minority font '{fam}' ({coverage*100:.1f}% coverage)",
                            normalized_score=round(w, 4),
                            confidence_contribution=round(w, 4),
                            limitations=[
                                "Analysis covers the first page only; multi-page context may change interpretation.",
                                "Legitimate documents use multiple fonts for headings, captions, and watermarks.",
                                "Font name normalization may group distinct fonts incorrectly.",
                                "Embedded subset names may not reflect the true font family.",
                            ],
                            metadata={
                                "font_raw": span.get("font", ""),
                                "family_normalized": fam,
                                "majority_family": majority_fam,
                                "minority_span_count": len(spans_by_family[fam]),
                                "total_spans": total_spans,
                                "coverage_pct": round(coverage * 100, 2),
                            },
                        )],
                        annotation={"x": round(x, 4), "y": round(y, 4),
                                    "w": round(sw, 4), "h": round(sh, 4)},
                    ))
                    finding_id += 1

        # ── 3. Render first page as PNG ──────────────────────────────────────
        img_filename = f"{uuid4().hex}.png"
        img_path = os.path.join(outputs_dir, img_filename)
        mat = fitz.Matrix(1.5, 1.5)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        pix.save(img_path)
        page_aspect = round(pix.height / pix.width, 4)

    finally:
        doc.close()

    # ── 4. Verdict ───────────────────────────────────────────────────────────
    verdict, confidence = compute_verdict(min(total_score, 1.0))

    meta_finding_count = sum(1 for f in findings if "metadata" in f.title.lower())
    annotations = [
        {"id": f.id, "severity": f.severity, **f.annotation, "title": f.title}
        for f in findings if f.annotation
    ]

    return {
        "filename_hint": None,
        "analyzer_version": ANALYZER_VERSION,
        "metrics": {
            "pixel_anomalies": 0,
            "font_shifts": font_shifts,
            "metadata_flags": meta_finding_count,
            "compression_layers": xref_updates,
        },
        "confidence": confidence,
        "verdict": verdict,
        "findings": [f.to_dict() for f in findings],
        "annotations": annotations,
        "limitations": ANALYZER_LIMITATIONS + [
            "Font analysis is restricted to the first page of the document.",
            "ELA (pixel-level) analysis is not performed on PDF files.",
            "Digital signature cryptographic validity is not verified.",
        ],
        "page_image_filename": img_filename,
        "page_aspect": page_aspect,
    }


def _fallback_result() -> dict:
    return {
        "filename_hint": None,
        "analyzer_version": ANALYZER_VERSION,
        "metrics": {"pixel_anomalies": 0, "font_shifts": 0,
                    "metadata_flags": 0, "compression_layers": 0},
        "confidence": 5,
        "verdict": "uncertain",
        "findings": [{
            "id": 1, "severity": "low",
            "title": "Analysis unavailable",
            "description": "The PDF rendering library (PyMuPDF) is not installed. "
                           "Full forensic analysis could not be performed.",
            "meta": ["LIBRARY MISSING"], "evidence": [],
        }],
        "annotations": [],
        "limitations": ANALYZER_LIMITATIONS + ["PyMuPDF is not installed; analysis was not possible."],
        "page_image_filename": None,
        "page_aspect": 1.294,
    }
