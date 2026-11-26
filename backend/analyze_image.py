"""
Image forensic analyzer — Veritas v3 (ensemble mode).

Delegates to the parallel worker ensemble (ensemble.py) which runs five
independent detectors concurrently:

  1. Error Level Analysis (ELA)
  2. EXIF / metadata analysis
  3. Camera noise residual inconsistency
  4. JPEG ghost / double-compression detection
  5. Copy-move (clone region) detection

Scores are fused via weighted majority voting with an IoU spatial
consensus bonus.  Results are cached by perceptual hash (1-hour TTL).

The original single-tool ELA+EXIF logic is kept as a fallback for
environments where numpy or imagehash are unavailable.
"""
from __future__ import annotations

import io
import os
import statistics
from uuid import uuid4

from PIL import Image, ImageChops

try:
    import exifread
    import logging as _logging
    _logging.getLogger("exifread").setLevel(_logging.CRITICAL)
    HAS_EXIFREAD = True
except ImportError:
    HAS_EXIFREAD = False

from schema import (
    ANALYZER_VERSION, ANALYZER_LIMITATIONS,
    Evidence, Finding, compute_verdict,
)

# ── Try to import the ensemble; fall back gracefully ─────────────────────────
try:
    from ensemble import run_ensemble
    HAS_ENSEMBLE = True
except ImportError:
    HAS_ENSEMBLE = False

# ── Legacy weights (fallback path only) ──────────────────────────────────────
_W = {
    "exif_editing_software":   0.25,
    "exif_timestamp_mismatch": 0.12,
    "exif_missing_on_jpeg":    0.06,
    "ela_high_confidence":     0.38,
    "ela_medium_confidence":   0.20,
    "ela_unreliable_penalty":  -0.08,
}

_ELA_QUALITY      = 90
_ELA_BLOCK        = 16
_ELA_PERCENTILE   = 95
_ELA_MIN_AREA     = 0.02
_ELA_SIGNAL_RATIO = 2.5
_ELA_NOISY_MEAN   = 60

_EDIT_SOFTWARE: list[str] = [
    "photoshop", "gimp", "affinity", "paintshop", "snapseed",
    "lightroom", "darktable", "capture one", "pixelmator",
    "paint.net", "canva", "luminar",
]


# ── Main entry point ──────────────────────────────────────────────────────────

def analyze_image(file_path: str, outputs_dir: str) -> dict:
    """
    Run the parallel ensemble analysis (or fall back to legacy ELA+EXIF).
    Always returns a dict conforming to the Veritas API schema.
    """
    if HAS_ENSEMBLE:
        try:
            return run_ensemble(file_path, outputs_dir)
        except Exception:
            pass   # fall through to legacy path

    return _legacy_analyze(file_path, outputs_dir)


# ── Legacy single-tool path (fallback) ───────────────────────────────────────

def _ela_image(rgb: Image.Image, quality: int = _ELA_QUALITY) -> Image.Image:
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    recompressed = Image.open(buf).convert("RGB")
    diff = ImageChops.difference(rgb, recompressed)
    extrema = diff.getextrema()
    max_val = max(e[1] for e in extrema) or 1
    scale = 255.0 / max_val
    return diff.point(lambda p: min(255, int(p * scale)))


def _block_stats(ela_gray_pixels: list[int], w: int, h: int,
                 block: int = _ELA_BLOCK) -> tuple[list[tuple], float]:
    cols = w // block
    rows = h // block
    if cols == 0 or rows == 0:
        return [], sum(ela_gray_pixels) / max(len(ela_gray_pixels), 1)

    block_avgs: list[tuple[int, int, float]] = []
    for r in range(rows):
        for c in range(cols):
            vals: list[int] = []
            for dy in range(block):
                row_off = (r * block + dy) * w
                for dx in range(block):
                    idx = row_off + c * block + dx
                    if idx < len(ela_gray_pixels):
                        vals.append(ela_gray_pixels[idx])
            if vals:
                block_avgs.append((r, c, sum(vals) / len(vals)))

    whole_mean = sum(ela_gray_pixels) / max(len(ela_gray_pixels), 1)
    return block_avgs, whole_mean


def _find_ela_regions(ela_img: Image.Image) -> tuple[list[dict], float, bool]:
    w, h = ela_img.size
    ela_gray = ela_img.convert("L")
    pixels = list(ela_gray.getdata())
    block_avgs, whole_mean = _block_stats(pixels, w, h)
    is_unreliable = whole_mean > _ELA_NOISY_MEAN

    if not block_avgs:
        return [], whole_mean, is_unreliable

    avgs = [b[2] for b in block_avgs]
    try:
        threshold = statistics.quantiles(avgs, n=100)[_ELA_PERCENTILE - 1]
    except Exception:
        threshold = max(avgs) * 0.90

    hot_set = {(r, c) for r, c, v in block_avgs if v > threshold}
    if not hot_set:
        return [], whole_mean, is_unreliable

    visited: set[tuple[int, int]] = set()
    regions: list[dict] = []

    for start in list(hot_set):
        if start in visited:
            continue
        queue = [start]
        component: list[tuple[int, int]] = []
        while queue:
            node = queue.pop()
            if node in visited:
                continue
            visited.add(node)
            component.append(node)
            nr, nc = node
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nb = (nr + dr, nc + dc)
                    if nb in hot_set and nb not in visited:
                        queue.append(nb)

        if not component:
            continue
        rs = [p[0] for p in component]
        cs = [p[1] for p in component]
        area_frac = len(component) / max(len(block_avgs), 1)
        if area_frac < _ELA_MIN_AREA:
            continue

        rmin, rmax = min(rs), max(rs)
        cmin, cmax = min(cs), max(cs)
        rs_set = set(rs)
        cs_set = set(cs)
        region_vals = [v for r, c, v in block_avgs
                       if r in rs_set and c in cs_set]
        region_mean = sum(region_vals) / max(len(region_vals), 1)

        if whole_mean > 0 and region_mean / whole_mean < _ELA_SIGNAL_RATIO:
            continue

        regions.append({
            "x": round(cmin * _ELA_BLOCK / w, 4),
            "y": round(rmin * _ELA_BLOCK / h, 4),
            "w": round((cmax - cmin + 1) * _ELA_BLOCK / w, 4),
            "h": round((rmax - rmin + 1) * _ELA_BLOCK / h, 4),
            "region_mean": round(region_mean, 1),
            "whole_mean": round(whole_mean, 1),
            "signal_ratio": round(region_mean / max(whole_mean, 1), 2),
            "area_frac": round(area_frac, 4),
        })

    regions.sort(key=lambda r: -r["signal_ratio"])
    return regions[:5], whole_mean, is_unreliable


def _read_exif(file_path: str) -> dict[str, str]:
    if not HAS_EXIFREAD:
        return {}
    try:
        with open(file_path, "rb") as f:
            tags = exifread.process_file(f, stop_tag="UNDEF", details=False)
        return {str(k): str(v) for k, v in tags.items()}
    except Exception:
        return {}


def _is_jpeg(file_path: str) -> bool:
    with open(file_path, "rb") as f:
        return f.read(3) == b"\xff\xd8\xff"


def _legacy_analyze(file_path: str, outputs_dir: str) -> dict:
    findings: list[Finding] = []
    finding_id = 1
    total_score = 0.0

    img = Image.open(file_path)
    orig_rgb = img.convert("RGB")
    w, h = orig_rgb.size
    is_jpeg = _is_jpeg(file_path)

    exif = _read_exif(file_path)
    exif_score = 0.0
    exif_issues: list[str] = []
    exif_tags: list[str] = ["EXIF"]
    exif_evidence: list[Evidence] = []

    software = exif.get("Image Software", "")
    if software and any(e in software.lower() for e in _EDIT_SOFTWARE):
        exif_score += _W["exif_editing_software"]
        exif_issues.append(f"Image editing software detected in EXIF: '{software}'")
        exif_tags.append("EDITING SOFTWARE")
        exif_evidence.append(Evidence(
            method="EXIF Software tag analysis",
            signal=f"Image Software = '{software}'",
            normalized_score=_W["exif_editing_software"],
            confidence_contribution=_W["exif_editing_software"],
            limitations=[
                "Images are frequently processed by editing software for legitimate reasons.",
                "The Software tag can be set or cleared by any application.",
            ],
            metadata={"software": software},
        ))

    dt_orig = exif.get("EXIF DateTimeOriginal", "")
    dt_dig  = exif.get("EXIF DateTimeDigitized", "")
    if dt_orig and dt_dig and dt_orig != dt_dig:
        exif_score += _W["exif_timestamp_mismatch"]
        exif_issues.append(
            f"Capture timestamp ({dt_orig}) and digitization timestamp ({dt_dig}) differ"
        )
        exif_tags.append("TIMESTAMP MISMATCH")
        exif_evidence.append(Evidence(
            method="EXIF DateTimeOriginal vs DateTimeDigitized comparison",
            signal=f"DateTimeOriginal={dt_orig}, DateTimeDigitized={dt_dig}",
            normalized_score=_W["exif_timestamp_mismatch"],
            confidence_contribution=_W["exif_timestamp_mismatch"],
            limitations=[
                "Timestamps can diverge when images are scanned, transcoded, or transferred across time zones.",
                "Some cameras set these fields inconsistently.",
            ],
            metadata={"dt_original": dt_orig, "dt_digitized": dt_dig},
        ))

    if is_jpeg and not exif:
        exif_score += _W["exif_missing_on_jpeg"]
        exif_issues.append("JPEG image has no EXIF metadata")
        exif_tags.append("EXIF STRIPPED")
        exif_evidence.append(Evidence(
            method="EXIF presence check on JPEG",
            signal="No EXIF tags found in JPEG file",
            normalized_score=_W["exif_missing_on_jpeg"],
            confidence_contribution=_W["exif_missing_on_jpeg"],
            limitations=[
                "EXIF is routinely stripped by social media platforms and privacy tools.",
                "Screenshots and web-sourced images typically have no EXIF.",
            ],
            metadata={"file_is_jpeg": True},
        ))

    if exif_score > 0 and exif_issues:
        total_score += exif_score
        sev = "high" if exif_score >= 0.25 else "medium"
        findings.append(Finding(
            id=finding_id,
            severity=sev,
            title="EXIF metadata anomalies",
            description=(
                "The image's embedded EXIF metadata contains signals consistent with "
                "post-capture processing. " + " ".join(exif_issues) + "."
            ),
            meta=exif_tags,
            evidence=exif_evidence,
        ))
        finding_id += 1

    ela_img = _ela_image(orig_rgb)
    regions, whole_ela_mean, ela_unreliable = _find_ela_regions(ela_img)
    pixel_anomalies = len(regions)

    if ela_unreliable:
        total_score += _W["ela_unreliable_penalty"]
        findings.append(Finding(
            id=finding_id,
            severity="low",
            title="ELA analysis unreliable — high global compression noise",
            description=(
                f"The whole-image ELA mean ({whole_ela_mean:.0f}/255) exceeds the "
                f"reliability threshold ({_ELA_NOISY_MEAN}/255)."
            ),
            meta=["ELA UNRELIABLE", f"GLOBAL ELA MEAN: {whole_ela_mean:.0f}"],
            evidence=[Evidence(
                method="Error Level Analysis — global mean check",
                signal=f"whole-image ELA mean = {whole_ela_mean:.1f}/255",
                normalized_score=0.0,
                confidence_contribution=_W["ela_unreliable_penalty"],
                limitations=["ELA is less discriminating on highly compressed source images."],
                metadata={"whole_ela_mean": round(whole_ela_mean, 1)},
            )],
        ))
        finding_id += 1

    for i, reg in enumerate(regions):
        sev = "high" if i == 0 and not ela_unreliable else "medium"
        w_contrib = _W["ela_high_confidence"] if sev == "high" else _W["ela_medium_confidence"]
        if ela_unreliable:
            w_contrib *= 0.5
        total_score += w_contrib

        findings.append(Finding(
            id=finding_id,
            severity=sev,
            title=f"Pixel-level ELA anomaly (region {i+1})",
            description=(
                f"Error Level Analysis shows this region has a compression residual mean of "
                f"{reg['region_mean']:.0f}/255 ({reg['signal_ratio']:.1f}× the whole-image "
                f"mean of {reg['whole_mean']:.0f}/255)."
            ),
            meta=[
                f"ELA MEAN: {reg['region_mean']:.0f}/255",
                f"SIGNAL RATIO: {reg['signal_ratio']:.1f}×",
                f"REGION AREA: {reg['area_frac']*100:.1f}%",
                "DOUBLE COMPRESSION" if not ela_unreliable else "ELA LOW CONFIDENCE",
            ],
            evidence=[Evidence(
                method=f"Error Level Analysis (Q={_ELA_QUALITY}) — {_ELA_PERCENTILE}th-percentile",
                signal=(
                    f"region mean {reg['region_mean']:.1f}, "
                    f"whole-image mean {reg['whole_mean']:.1f}, "
                    f"ratio {reg['signal_ratio']:.2f}"
                ),
                normalized_score=round(w_contrib, 4),
                confidence_contribution=round(w_contrib, 4),
                limitations=[
                    "ELA cannot distinguish paste-in from JPEG re-save or format conversion.",
                    "ELA is a supporting indicator only.",
                ],
                metadata={
                    "region_x": reg["x"], "region_y": reg["y"],
                    "signal_ratio": reg["signal_ratio"],
                    "ela_quality": _ELA_QUALITY,
                    "ela_unreliable": ela_unreliable,
                },
            )],
            annotation={"x": reg["x"], "y": reg["y"], "w": reg["w"], "h": reg["h"]},
        ))
        finding_id += 1

    ela_colored = ela_img.convert("RGBA")
    r_ch, g_ch, b_ch, _ = ela_colored.split()
    ela_overlay = Image.merge("RGBA", [b_ch, r_ch, g_ch, Image.new("L", ela_img.size, 70)])
    blended = Image.alpha_composite(orig_rgb.convert("RGBA"), ela_overlay)
    img_filename = f"{uuid4().hex}.png"
    blended.convert("RGB").save(os.path.join(outputs_dir, img_filename), "PNG")
    page_aspect = round(h / w, 4)

    verdict, confidence = compute_verdict(min(total_score, 1.0))
    annotations = [
        {"id": f.id, "severity": f.severity, **f.annotation, "title": f.title}
        for f in findings if f.annotation
    ]

    return {
        "filename_hint":      None,
        "analyzer_version":   ANALYZER_VERSION,
        "ensemble":           False,
        "metrics": {
            "pixel_anomalies":    pixel_anomalies,
            "font_shifts":        0,
            "metadata_flags":     1 if exif_score > 0 else 0,
            "compression_layers": len(regions),
        },
        "confidence":         confidence,
        "verdict":            verdict,
        "findings":           [f.to_dict() for f in findings],
        "annotations":        annotations,
        "limitations":        ANALYZER_LIMITATIONS + [
            f"ELA uses JPEG re-compression at quality={_ELA_QUALITY}; results vary with source compression.",
            "Clone detection and noise-field analysis are not available in legacy mode.",
        ],
        "page_image_filename": img_filename,
        "page_aspect":         page_aspect,
    }
