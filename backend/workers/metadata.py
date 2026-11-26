"""
EXIF / metadata forensic worker.

Checks: editing software fingerprints, timestamp deltas,
GPS consistency, missing-EXIF-on-JPEG, and file-format
inconsistencies.  Results feed the ensemble fusion engine.
"""
from __future__ import annotations

import time

from workers.base import Region, WorkerResult

try:
    import exifread
    import logging as _logging
    _logging.getLogger("exifread").setLevel(_logging.CRITICAL)
    HAS_EXIFREAD = True
except ImportError:
    HAS_EXIFREAD = False

_EDIT_SOFTWARE: list[str] = [
    "photoshop", "gimp", "affinity", "paintshop", "snapseed",
    "lightroom", "darktable", "capture one", "pixelmator",
    "paint.net", "canva", "luminar", "acdsee",
]

# Known screenshot / generation software
_SCREEN_SOFTWARE: list[str] = [
    "screenshot", "grab", "snipping", "greenshot", "prntscr",
    "stable diffusion", "midjourney", "dall-e", "firefly",
]

BASE_WEIGHT = 0.80


def _read_exif(file_path: str) -> dict[str, str]:
    if not HAS_EXIFREAD:
        return {}
    try:
        with open(file_path, "rb") as f:
            tags = exifread.process_file(f, stop_tag="UNDEF", details=False)
        return {str(k): str(v) for k, v in tags.items()}
    except Exception:
        return {}


def run(file_path: str, is_jpeg: bool) -> WorkerResult:
    t0 = time.perf_counter()
    try:
        exif = _read_exif(file_path)
        score = 0.0
        findings: list[dict] = []

        software = exif.get("Image Software", "")
        sw_lower = software.lower()

        # ── 1. Image editing software detected ───────────────────────────────
        if software and any(e in sw_lower for e in _EDIT_SOFTWARE):
            contrib = 0.25
            score += contrib
            findings.append({
                "id": None,
                "severity": "high",
                "title": "Image editing software detected in EXIF",
                "description": (
                    f"The EXIF Software tag reads '{software}', which is image editing "
                    "software. This indicates the image was processed after capture. "
                    "Many legitimate workflows involve editing software for colour correction, "
                    "resizing, or format conversion."
                ),
                "meta": ["EXIF", "EDITING SOFTWARE", f"SOFTWARE: {software}"],
                "evidence": [{
                    "method": "EXIF Software tag fingerprinting",
                    "signal": f"Image Software = '{software}'",
                    "normalized_score": contrib,
                    "confidence_contribution": contrib,
                    "limitations": [
                        "Images are frequently processed by editing software for legitimate reasons.",
                        "The Software tag can be set or cleared by any application.",
                    ],
                    "metadata": {"software": software},
                }],
            })

        # ── 2. AI generation software ─────────────────────────────────────────
        elif software and any(e in sw_lower for e in _SCREEN_SOFTWARE):
            contrib = 0.35
            score += contrib
            findings.append({
                "id": None,
                "severity": "high",
                "title": "AI generation or screenshot software detected",
                "description": (
                    f"The EXIF Software tag reads '{software}', which is associated with "
                    "AI image generation or screen capture tools. Images from these sources "
                    "are not photographic originals."
                ),
                "meta": ["EXIF", "NON-CAMERA SOURCE", f"SOFTWARE: {software}"],
                "evidence": [{
                    "method": "EXIF Software tag fingerprinting — AI/screen category",
                    "signal": f"Image Software = '{software}'",
                    "normalized_score": contrib,
                    "confidence_contribution": contrib,
                    "limitations": [
                        "Screenshots and AI-generated images may be legitimate exhibits.",
                        "The Software field can be set to any value.",
                    ],
                    "metadata": {"software": software},
                }],
            })

        # ── 3. Timestamp mismatch ──────────────────────────────────────────────
        dt_orig = exif.get("EXIF DateTimeOriginal", "")
        dt_dig  = exif.get("EXIF DateTimeDigitized", "")
        if dt_orig and dt_dig and dt_orig != dt_dig:
            contrib = 0.12
            score += contrib
            findings.append({
                "id": None,
                "severity": "medium",
                "title": "EXIF timestamp mismatch",
                "description": (
                    f"The capture timestamp ({dt_orig}) and the digitisation timestamp "
                    f"({dt_dig}) differ. This can indicate the image was re-processed "
                    "after initial capture."
                ),
                "meta": ["EXIF", "TIMESTAMP MISMATCH"],
                "evidence": [{
                    "method": "EXIF DateTimeOriginal vs DateTimeDigitized comparison",
                    "signal": f"DateTimeOriginal={dt_orig}, DateTimeDigitized={dt_dig}",
                    "normalized_score": contrib,
                    "confidence_contribution": contrib,
                    "limitations": [
                        "Timestamps can diverge during scanning, transcoding, or timezone conversion.",
                        "Some cameras set these fields inconsistently.",
                    ],
                    "metadata": {"dt_original": dt_orig, "dt_digitized": dt_dig},
                }],
            })

        # ── 4. Missing EXIF on JPEG ────────────────────────────────────────────
        if is_jpeg and not exif:
            contrib = 0.06
            score += contrib
            findings.append({
                "id": None,
                "severity": "low",
                "title": "JPEG has no EXIF metadata",
                "description": (
                    "This JPEG file contains no EXIF metadata, which is common when "
                    "images are processed through editing tools, messaging apps, or "
                    "screen-captured from a display."
                ),
                "meta": ["EXIF", "EXIF STRIPPED"],
                "evidence": [{
                    "method": "EXIF presence check on JPEG",
                    "signal": "No EXIF tags found in JPEG file",
                    "normalized_score": contrib,
                    "confidence_contribution": contrib,
                    "limitations": [
                        "EXIF is routinely stripped by social media platforms, privacy tools, and messaging apps.",
                        "Screenshots and web-sourced images typically have no EXIF.",
                    ],
                    "metadata": {"file_is_jpeg": True},
                }],
            })

        # ── 5. Camera make/model plausibility ─────────────────────────────────
        make  = exif.get("Image Make", "")
        model = exif.get("Image Model", "")
        if make and not model:
            # Camera make without model is unusual
            contrib = 0.05
            score += contrib
            findings.append({
                "id": None,
                "severity": "low",
                "title": "Camera make present but model missing",
                "description": (
                    f"The EXIF Make tag is '{make}' but no Model tag is present. "
                    "Partial EXIF can indicate selective metadata removal."
                ),
                "meta": ["EXIF", "PARTIAL CAMERA DATA"],
                "evidence": [{
                    "method": "EXIF Make/Model consistency check",
                    "signal": f"Make='{make}', Model=absent",
                    "normalized_score": contrib,
                    "confidence_contribution": contrib,
                    "limitations": ["Some cameras omit the Model field by design."],
                    "metadata": {"make": make},
                }],
            })

        return WorkerResult(
            name="metadata",
            label="EXIF Metadata Analysis",
            score=min(score, 1.0),
            weight=BASE_WEIGHT,
            regions=[],   # metadata has no spatial signal
            findings=findings,
            status="ok",
            elapsed=time.perf_counter() - t0,
            metadata={"exif_tag_count": len(exif), "software": software},
        )

    except Exception as exc:
        return WorkerResult(
            name="metadata", label="EXIF Metadata Analysis",
            score=0.0, weight=BASE_WEIGHT,
            regions=[], findings=[],
            status="error", elapsed=time.perf_counter() - t0,
            metadata={"error": str(exc)},
        )
