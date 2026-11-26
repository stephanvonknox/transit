"""
Error Level Analysis worker.

Detects regions saved at a different JPEG compression level from the rest
of the image — consistent with content pasted from a different source.

Conservative thresholds:
  - 95th-percentile block threshold
  - Minimum region area ≥ 2% of image
  - Signal ratio ≥ 2.5× whole-image mean
  - If global ELA mean > 60, marks result as low-confidence
"""
from __future__ import annotations

import io
import statistics
import time
from typing import Any

from PIL import Image, ImageChops

from workers.base import Region, WorkerResult

_ELA_QUALITY      = 90
_ELA_BLOCK        = 16
_ELA_PERCENTILE   = 95
_ELA_MIN_AREA     = 0.02
_ELA_SIGNAL_RATIO = 2.5
_ELA_NOISY_MEAN   = 60

# Base weight in the fusion ensemble
BASE_WEIGHT = 1.20   # ELA is the primary pixel-level signal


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


def _block_stats(pixels: list[int], w: int, h: int,
                 block: int = _ELA_BLOCK) -> tuple[list[tuple], float]:
    cols = w // block
    rows = h // block
    if cols == 0 or rows == 0:
        return [], sum(pixels) / max(len(pixels), 1)

    block_avgs: list[tuple[int, int, float]] = []
    for r in range(rows):
        for c in range(cols):
            vals: list[int] = []
            for dy in range(block):
                row_off = (r * block + dy) * w
                for dx in range(block):
                    idx = row_off + c * block + dx
                    if idx < len(pixels):
                        vals.append(pixels[idx])
            if vals:
                block_avgs.append((r, c, sum(vals) / len(vals)))

    whole_mean = sum(pixels) / max(len(pixels), 1)
    return block_avgs, whole_mean


def run(file_path: str, orig_rgb: Image.Image, is_jpeg: bool) -> WorkerResult:
    t0 = time.perf_counter()
    try:
        ela_img = _ela_image(orig_rgb)
        w, h = ela_img.size
        ela_gray = ela_img.convert("L")
        pixels = list(ela_gray.getdata())
        block_avgs, whole_mean = _block_stats(pixels, w, h)
        is_unreliable = whole_mean > _ELA_NOISY_MEAN

        regions: list[Region] = []
        ela_score = 0.0
        findings: list[dict] = []

        if block_avgs:
            avgs = [b[2] for b in block_avgs]
            try:
                threshold = statistics.quantiles(avgs, n=100)[_ELA_PERCENTILE - 1]
            except Exception:
                threshold = max(avgs) * 0.90

            hot_set = {(r, c) for r, c, v in block_avgs if v > threshold}
            visited: set[tuple[int, int]] = set()
            raw_regions: list[dict[str, Any]] = []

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

                raw_regions.append({
                    "x": round(cmin * _ELA_BLOCK / w, 4),
                    "y": round(rmin * _ELA_BLOCK / h, 4),
                    "w": round((cmax - cmin + 1) * _ELA_BLOCK / w, 4),
                    "h": round((rmax - rmin + 1) * _ELA_BLOCK / h, 4),
                    "region_mean": round(region_mean, 1),
                    "whole_mean": round(whole_mean, 1),
                    "signal_ratio": round(region_mean / max(whole_mean, 1), 2),
                    "area_frac": round(area_frac, 4),
                })

            raw_regions.sort(key=lambda r: -r["signal_ratio"])
            raw_regions = raw_regions[:5]

            for i, reg in enumerate(raw_regions):
                sev = "high" if i == 0 and not is_unreliable else "medium"
                w_contrib = 0.38 if sev == "high" else 0.20
                if is_unreliable:
                    w_contrib *= 0.5
                ela_score += w_contrib

                regions.append(Region(
                    x=reg["x"], y=reg["y"],
                    w=reg["w"], h=reg["h"],
                    score=round(min(reg["signal_ratio"] / 6.0, 1.0), 3),
                ))

                findings.append({
                    "id": None,
                    "severity": sev,
                    "title": f"ELA anomaly (region {i+1})",
                    "description": (
                        f"Error Level Analysis shows this region has a compression residual "
                        f"of {reg['region_mean']:.0f}/255 — {reg['signal_ratio']:.1f}× the "
                        f"whole-image mean of {reg['whole_mean']:.0f}/255. "
                        "Such a disparity is consistent with content originating from a "
                        "differently compressed source."
                    ),
                    "meta": [
                        f"ELA MEAN: {reg['region_mean']:.0f}/255",
                        f"SIGNAL RATIO: {reg['signal_ratio']:.1f}×",
                        f"REGION AREA: {reg['area_frac']*100:.1f}%",
                        "ELA LOW CONFIDENCE" if is_unreliable else "DOUBLE COMPRESSION",
                    ],
                    "evidence": [{
                        "method": f"Error Level Analysis (Q={_ELA_QUALITY}) — {_ELA_PERCENTILE}th-percentile",
                        "signal": (
                            f"region mean {reg['region_mean']:.1f}, "
                            f"whole-image mean {reg['whole_mean']:.1f}, "
                            f"ratio {reg['signal_ratio']:.2f}"
                        ),
                        "normalized_score": round(w_contrib, 4),
                        "confidence_contribution": round(w_contrib, 4),
                        "limitations": [
                            "ELA cannot distinguish paste-in from JPEG re-save or format conversion.",
                            "Results are less reliable on images compressed below JPEG Q70.",
                            "ELA is a supporting indicator only.",
                        ],
                        "metadata": {
                            "region_x": reg["x"], "region_y": reg["y"],
                            "signal_ratio": reg["signal_ratio"],
                            "ela_unreliable": is_unreliable,
                        },
                    }],
                    "annotation": {"x": reg["x"], "y": reg["y"],
                                   "w": reg["w"], "h": reg["h"]},
                })

        if is_unreliable and not raw_regions:
            ela_score = max(ela_score - 0.08, 0.0)

        score = min(ela_score, 1.0)
        return WorkerResult(
            name="ela",
            label="Error Level Analysis",
            score=score,
            weight=BASE_WEIGHT if is_jpeg else 0.4,  # down-weight on non-JPEG
            regions=regions,
            findings=findings,
            status="ok",
            elapsed=time.perf_counter() - t0,
            metadata={
                "whole_ela_mean": round(whole_mean, 1),
                "is_unreliable": is_unreliable,
                "ela_image": ela_img,   # passed to ensemble for heatmap rendering
            },
        )

    except Exception as exc:
        return WorkerResult(
            name="ela", label="Error Level Analysis",
            score=0.0, weight=BASE_WEIGHT,
            regions=[], findings=[],
            status="error", elapsed=time.perf_counter() - t0,
            metadata={"error": str(exc)},
        )
