"""
DOCX forensic analyzer — Veritas v2.

Examines: core/app properties, revision history, author/editor mismatch,
track-change markup, font distribution, and embedded media inventory.
Produces an evidence-ledger result with conservative scoring and safe language.
"""
from __future__ import annotations

import os
import zipfile
from uuid import uuid4

try:
    from docx import Document
    from docx.oxml.ns import qn
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

from schema import (
    ANALYZER_VERSION, ANALYZER_LIMITATIONS,
    Evidence, Finding, compute_verdict,
)

# ── Deterministic scoring weights ─────────────────────────────────────────────
_W = {
    "author_editor_mismatch":    0.20,
    "high_revision_count":       0.15,
    "created_modified_delta":    0.10,
    "track_changes_present":     0.18,  # per 5 changes, capped at 0.30
    "font_excess":               0.10,  # per extra font family beyond 2, capped at 0.20
    "embedded_media":            0.08,  # per unexpected embedded object, capped at 0.16
}

_REVISION_THRESHOLD = 8    # revisions above this are flagged
_FONT_THRESHOLD     = 2    # distinct font families above this are flagged


def _font_family(name: str) -> str:
    if not name:
        return ""
    return name.lower().replace(" ", "").replace("-", "")


def _list_embedded_media(file_path: str) -> list[dict]:
    """
    DOCX is a ZIP. Walk word/media/ for unexpected embedded objects.
    Returns list of {name, size_bytes} for non-image entries.
    """
    media: list[dict] = []
    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            for entry in zf.infolist():
                if not entry.filename.startswith("word/media/"):
                    continue
                name = entry.filename.split("/")[-1]
                ext  = name.rsplit(".", 1)[-1].lower() if "." in name else ""
                media.append({
                    "name": name,
                    "size_bytes": entry.file_size,
                    "extension": ext,
                })
    except Exception:
        pass
    return media


# ── Main analyzer ─────────────────────────────────────────────────────────────

def analyze_docx(file_path: str, outputs_dir: str) -> dict:
    if not HAS_DOCX:
        return _fallback()

    findings: list[Finding] = []
    finding_id = 1
    total_score = 0.0

    doc = Document(file_path)
    props = doc.core_properties

    author           = (props.author or "").strip()
    last_modified_by = (props.last_modified_by or "").strip()
    revision         = props.revision or 0
    created          = props.created
    modified         = props.modified

    # ── 1. Author / last-editor mismatch ────────────────────────────────────
    if (author and last_modified_by
            and author.lower() != last_modified_by.lower()):
        contrib = _W["author_editor_mismatch"]
        total_score += contrib
        findings.append(Finding(
            id=finding_id,
            severity="medium",
            title="Author / last-editor identity mismatch",
            description=(
                f"The document was originally authored by '{author}' but the last "
                f"recorded editor is '{last_modified_by}'. This is consistent with "
                "a document that was edited by a different party after creation. "
                "This is also common in collaborative workflows and does not by itself "
                "establish fraudulent alteration."
            ),
            meta=["METADATA", "AUTHOR MISMATCH",
                  f"AUTHOR: {author}", f"LAST EDITOR: {last_modified_by}"],
            evidence=[Evidence(
                method="Core document properties — author vs last_modified_by comparison",
                signal=f"author='{author}', last_modified_by='{last_modified_by}'",
                normalized_score=round(contrib, 4),
                confidence_contribution=round(contrib, 4),
                limitations=[
                    "Document collaboration routinely involves multiple named editors.",
                    "The last_modified_by field updates automatically on any save.",
                    "These fields can be set to arbitrary values by any Office application.",
                ],
                metadata={"author": author, "last_modified_by": last_modified_by},
            )],
        ))
        finding_id += 1

    # ── 2. Revision count ────────────────────────────────────────────────────
    if isinstance(revision, int) and revision > _REVISION_THRESHOLD:
        contrib = _W["high_revision_count"]
        total_score += contrib
        findings.append(Finding(
            id=finding_id,
            severity="medium",
            title="High revision count",
            description=(
                f"The document's revision counter is {revision}, "
                f"which is above the threshold of {_REVISION_THRESHOLD}. "
                "A high revision count indicates the document passed through multiple "
                "save cycles, which may correlate with extensive editing. "
                "This is common in iteratively drafted documents and does not confirm tampering."
            ),
            meta=["METADATA", f"REVISION COUNT: {revision}"],
            evidence=[Evidence(
                method="Core document properties — revision field",
                signal=f"revision={revision} (threshold={_REVISION_THRESHOLD})",
                normalized_score=round(contrib, 4),
                confidence_contribution=round(contrib, 4),
                limitations=[
                    "Revision counters increment on every save, including auto-saves.",
                    "Legitimate working drafts commonly exceed 50+ revisions.",
                ],
                metadata={"revision": revision, "threshold": _REVISION_THRESHOLD},
            )],
        ))
        finding_id += 1

    # ── 3. Creation / modification delta ────────────────────────────────────
    if created and modified:
        try:
            delta_days = (modified - created).days
            if delta_days > 0:
                contrib = _W["created_modified_delta"]
                total_score += contrib
                findings.append(Finding(
                    id=finding_id,
                    severity="low",
                    title="Document modified after creation",
                    description=(
                        f"The document was created on {created.date()} and last "
                        f"modified on {modified.date()} ({delta_days} day(s) later). "
                        "Post-creation modification is normal in virtually all document "
                        "workflows; this finding is only significant in combination with "
                        "other anomalies."
                    ),
                    meta=["METADATA", f"DELTA: {delta_days} day(s)",
                          f"CREATED: {created.date()}", f"MODIFIED: {modified.date()}"],
                    evidence=[Evidence(
                        method="Core document properties — created vs modified timestamp",
                        signal=f"delta={delta_days} days",
                        normalized_score=round(contrib, 4),
                        confidence_contribution=round(contrib, 4),
                        limitations=[
                            "Any document that is saved after creation will show a positive delta.",
                            "Timestamp fields can be set to arbitrary values.",
                        ],
                        metadata={
                            "created": str(created.date()),
                            "modified": str(modified.date()),
                            "delta_days": delta_days,
                        },
                    )],
                ))
                finding_id += 1
        except Exception:
            pass

    # ── 4. Track-change markup ───────────────────────────────────────────────
    body = doc.element.body
    ins_els = body.findall(f".//{qn('w:ins')}")
    del_els = body.findall(f".//{qn('w:del')}")
    change_count = len(ins_els) + len(del_els)

    if change_count > 0:
        contrib = min(
            (change_count / 5) * _W["track_changes_present"],
            0.30,
        )
        total_score += contrib
        sev = "high" if change_count > 10 else "medium"
        findings.append(Finding(
            id=finding_id,
            severity=sev,
            title="Track-change markup present",
            description=(
                f"The document contains {len(ins_els)} tracked insertion(s) and "
                f"{len(del_els)} tracked deletion(s). "
                "Track changes are a standard Office feature; their presence indicates "
                "the document was actively edited with revision tracking enabled. "
                "This is consistent with, but does not prove, post-hoc content modification."
            ),
            meta=[
                "TRACK CHANGES",
                f"{len(ins_els)} INSERTIONS",
                f"{len(del_els)} DELETIONS",
            ],
            evidence=[Evidence(
                method="OPC XML — w:ins and w:del element count",
                signal=f"{len(ins_els)} insertions, {len(del_els)} deletions",
                normalized_score=round(contrib, 4),
                confidence_contribution=round(contrib, 4),
                limitations=[
                    "Track changes are routinely used in legitimate collaborative editing.",
                    "Track changes can be accepted or rejected without altering the file's revision-markup structure.",
                ],
                metadata={
                    "insertions": len(ins_els),
                    "deletions": len(del_els),
                    "total_changes": change_count,
                },
            )],
        ))
        finding_id += 1

    # ── 5. Font distribution ─────────────────────────────────────────────────
    font_counts: dict[str, int] = {}
    for para in doc.paragraphs:
        for run in para.runs:
            fam = _font_family(run.font.name or "")
            if fam:
                font_counts[fam] = font_counts.get(fam, 0) + 1

    extra_fonts = max(0, len(font_counts) - _FONT_THRESHOLD)
    if extra_fonts > 0:
        contrib = min(extra_fonts * _W["font_excess"], 0.20)
        total_score += contrib
        minority_fams = sorted(font_counts, key=font_counts.get)[:extra_fonts]
        findings.append(Finding(
            id=finding_id,
            severity="medium",
            title="Excess font families",
            description=(
                f"The document uses {len(font_counts)} distinct font families "
                f"({', '.join(sorted(font_counts.keys())[:6])}). "
                f"Simple documents typically use {_FONT_THRESHOLD} or fewer. "
                "Rare font families in isolated runs can indicate content pasted "
                "from another source, though rich-formatted documents legitimately "
                "use many fonts."
            ),
            meta=[
                f"{len(font_counts)} FONTS DETECTED",
                f"MINORITY: {', '.join(f.upper() for f in minority_fams[:3])}",
                "FONT MISMATCH",
            ],
            evidence=[Evidence(
                method="Paragraph run font family enumeration",
                signal=f"{len(font_counts)} distinct families (threshold={_FONT_THRESHOLD})",
                normalized_score=round(contrib, 4),
                confidence_contribution=round(contrib, 4),
                limitations=[
                    "Templates, letterheads, and branded documents routinely use multiple fonts.",
                    "run.font.name reflects the explicit override; inherited theme fonts are not captured.",
                ],
                metadata={
                    "font_families": dict(font_counts),
                    "count": len(font_counts),
                    "threshold": _FONT_THRESHOLD,
                },
            )],
        ))
        finding_id += 1

    # ── 6. Embedded media inventory ──────────────────────────────────────────
    media_items = _list_embedded_media(file_path)
    unexpected = [m for m in media_items
                  if m["extension"] not in ("png", "jpg", "jpeg", "gif", "svg", "wmf", "emf")]
    if unexpected:
        contrib = min(len(unexpected) * _W["embedded_media"], 0.16)
        total_score += contrib
        names = ", ".join(m["name"] for m in unexpected[:5])
        findings.append(Finding(
            id=finding_id,
            severity="medium",
            title="Unexpected embedded objects",
            description=(
                f"The document ZIP archive contains {len(unexpected)} embedded object(s) "
                f"in word/media/ with non-standard extensions: {names}. "
                "Unexpected embedded objects may indicate hidden content or document "
                "reconstruction from multiple sources. Manual inspection is recommended."
            ),
            meta=[
                "EMBEDDED OBJECTS",
                f"COUNT: {len(unexpected)}",
                f"TYPES: {', '.join(set(m['extension'] for m in unexpected))}",
            ],
            evidence=[Evidence(
                method="DOCX ZIP — word/media/ inventory",
                signal=f"{len(unexpected)} non-image embedded objects",
                normalized_score=round(contrib, 4),
                confidence_contribution=round(contrib, 4),
                limitations=[
                    "OLE objects, charts, and equation editors produce non-image media entries legitimately.",
                    "Embedded fonts and theme files may also appear in unexpected locations.",
                ],
                metadata={"unexpected_objects": [
                    {"name": m["name"], "size_bytes": m["size_bytes"]}
                    for m in unexpected[:10]
                ]},
            )],
        ))
        finding_id += 1

    # ── 7. Generate document thumbnail ──────────────────────────────────────
    from PIL import Image, ImageDraw

    lines = [p.text[:80] for p in doc.paragraphs[:30] if p.text.strip()]
    img_w, img_h = 800, 1035
    thumb = Image.new("RGB", (img_w, img_h), "#FFFFFF")
    draw = ImageDraw.Draw(thumb)
    draw.rectangle([0, 0, img_w, 6], fill="#2F5D62")
    y = 40
    for i, line in enumerate(lines[:28]):
        sz = 17 if i == 0 else 12
        draw.text((40, y), line, fill="#1B2A2E")
        y += sz + 5
        if y > img_h - 40:
            break

    img_filename = f"{uuid4().hex}.png"
    thumb.save(os.path.join(outputs_dir, img_filename), "PNG")

    # ── 8. Verdict ───────────────────────────────────────────────────────────
    verdict, confidence = compute_verdict(min(total_score, 1.0))

    return {
        "filename_hint": None,
        "analyzer_version": ANALYZER_VERSION,
        "metrics": {
            "pixel_anomalies": 0,
            "font_shifts": extra_fonts,
            "metadata_flags": sum(1 for f in findings if "METADATA" in f.meta),
            "compression_layers": change_count,
        },
        "confidence": confidence,
        "verdict": verdict,
        "findings": [f.to_dict() for f in findings],
        "annotations": [],   # DOCX has no page renderer for spatial coordinates
        "limitations": ANALYZER_LIMITATIONS + [
            "DOCX analysis does not render pages; spatial annotation is not available.",
            "Embedded OLE objects are inventoried but not opened or analyzed.",
            "Macro analysis (VBA) is not performed.",
            "Digital signature validation is not performed.",
        ],
        "page_image_filename": img_filename,
        "page_aspect": round(img_h / img_w, 4),
    }


def _fallback() -> dict:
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
            "description": "The python-docx library is not installed. DOCX analysis could not be performed.",
            "meta": ["LIBRARY MISSING"], "evidence": [],
        }],
        "annotations": [],
        "limitations": ANALYZER_LIMITATIONS + ["python-docx is not installed; analysis was not possible."],
        "page_image_filename": None,
        "page_aspect": 1.294,
    }
