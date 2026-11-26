"""
Camera noise residual inconsistency worker.

Natural camera images exhibit consistent, spatially-uniform sensor noise.
When content from a different image is composited in, the local noise
texture in the pasted region often differs statistically from the
surrounding area — producing a spatial inconsistency in the noise residual.

Algorithm:
  1. Convert to grayscale.
  2. High-pass filter (subtract Gaussian blur) → noise residual map.
  3. Divide into 32×32 blocks; compute per-block std-dev.
  4. Use robust statistics (median + MAD) to find outlier blocks.
  5. Cluster spatially-adjacent outlier blocks → suspect regions.

Works on JPEG and PNG. Less informative on images with heavy artistic
filtering (film grain, heavy sharpening) — those are flagged as unreliable.
"""
from __future__ import annotations

import time

import numpy as np
from PIL import Image, ImageFilter

from workers.base import Region, WorkerResult

BLOCK_SIZE   = 32
MAD_FACTOR   = 3.5   # blocks beyond median + MAD_FACTOR*MAD are outliers
MIN_AREA_PCT = 0.02  # minimum cluster size (fraction of total blocks)
BASE_WEIGHT  = 0.90


def _noise_residual(gray_arr: np.ndarray) -> np.ndarray:
    """Return absolute high-frequency residual via Gaussian subtraction."""
    pil = Image.fromarray(gray_arr.astype(np.uint8))
    blurred = pil.filter(ImageFilter.GaussianBlur(radius=3))
    residual = np.abs(gray_arr.astype(np.float32) -
                      np.array(blurred, dtype=np.float32))
    return residual


def _block_stds(residual: np.ndarray, block: int = BLOCK_SIZE
                ) -> tuple[list[tuple[int, int, float]], float, float]:
    """
    Compute per-block standard deviation of the noise residual.
    Returns (block_list, median_std, mad).
    block_list: [(row, col, std), ...]
    """
    h, w = residual.shape
    rows, cols = h // block, w // block
    if rows == 0 or cols == 0:
        return [], 0.0, 0.0

    block_stds: list[tuple[int, int, float]] = []
    for r in range(rows):
        for c in range(cols):
            patch = residual[r*block:(r+1)*block, c*block:(c+1)*block]
            block_stds.append((r, c, float(np.std(patch))))

    stds = np.array([b[2] for b in block_stds])
    med  = float(np.median(stds))
    mad  = float(np.median(np.abs(stds - med))) or 1.0
    return block_stds, med, mad


def _cluster_outliers(outlier_set: set[tuple[int, int]],
                      total_blocks: int) -> list[dict]:
    """BFS-cluster spatially-adjacent outlier blocks into regions."""
    visited: set[tuple[int, int]] = set()
    clusters: list[list[tuple[int, int]]] = []

    for start in outlier_set:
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
                    if nb in outlier_set and nb not in visited:
                        queue.append(nb)
        if len(component) / max(total_blocks, 1) >= MIN_AREA_PCT:
            clusters.append(component)

    return [
        {
            "rmin": min(r for r, c in cl),
            "rmax": max(r for r, c in cl),
            "cmin": min(c for r, c in cl),
            "cmax": max(c for r, c in cl),
            "size": len(cl),
            "area_frac": round(len(cl) / max(total_blocks, 1), 4),
        }
        for cl in clusters
    ]


def run(file_path: str, orig_rgb: Image.Image, is_jpeg: bool) -> WorkerResult:
    t0 = time.perf_counter()
    try:
        arr = np.array(orig_rgb.convert("L"))
        h, w = arr.shape

        residual = _noise_residual(arr)
        block_stds, med, mad = _block_stds(residual)

        if not block_stds:
            return WorkerResult(
                name="noise", label="Noise Residual Analysis",
                score=0.0, weight=BASE_WEIGHT, regions=[], findings=[],
                status="skipped", elapsed=time.perf_counter() - t0,
                metadata={"reason": "image too small"},
            )

        # Global noise level check — very high noise = unreliable
        is_unreliable = med > 25.0   # heavily filtered / grain-heavy image
        threshold = med + MAD_FACTOR * mad
        total_blocks = len(block_stds)
        outlier_set = {(r, c) for r, c, s in block_stds if s > threshold}

        clusters = _cluster_outliers(outlier_set, total_blocks)
        clusters.sort(key=lambda cl: -cl["size"])
        clusters = clusters[:4]   # top 4 suspect regions

        score = 0.0
        regions: list[Region] = []
        findings: list[dict] = []

        for i, cl in enumerate(clusters):
            x_norm = round(cl["cmin"] * BLOCK_SIZE / w, 4)
            y_norm = round(cl["rmin"] * BLOCK_SIZE / h, 4)
            w_norm = round((cl["cmax"] - cl["cmin"] + 1) * BLOCK_SIZE / w, 4)
            h_norm = round((cl["rmax"] - cl["rmin"] + 1) * BLOCK_SIZE / h, 4)

            # Score contribution tapers for each additional region
            contrib = (0.28 if i == 0 else 0.12) * (0.5 if is_unreliable else 1.0)
            score += contrib

            reg_stds = [s for r, c, s in block_stds
                        if cl["rmin"] <= r <= cl["rmax"]
                        and cl["cmin"] <= c <= cl["cmax"]]
            reg_mean_std = float(np.mean(reg_stds)) if reg_stds else 0.0
            ratio = round(reg_mean_std / max(med, 1.0), 2)

            regions.append(Region(x=x_norm, y=y_norm, w=w_norm, h=h_norm,
                                  score=round(min(ratio / 4.0, 1.0), 3)))
            findings.append({
                "id": None,
                "severity": "high" if i == 0 and not is_unreliable else "medium",
                "title": f"Noise residual inconsistency (region {i+1})",
                "description": (
                    f"The local noise texture in this region has a standard deviation "
                    f"{ratio:.1f}× higher than the image median. "
                    "Significant noise discontinuities between neighbouring areas are "
                    "consistent with content composited from a source with different "
                    "capture characteristics."
                ),
                "meta": [
                    "NOISE ANALYSIS",
                    f"NOISE RATIO: {ratio:.1f}×",
                    f"AREA: {cl['area_frac']*100:.1f}%",
                    "LOW CONFIDENCE (filtered image)" if is_unreliable else "SPLICING INDICATOR",
                ],
                "evidence": [{
                    "method": "Gaussian noise residual — block std-dev outlier clustering",
                    "signal": (
                        f"region std {reg_mean_std:.1f}, image median {med:.1f}, "
                        f"ratio {ratio:.2f}, area {cl['area_frac']*100:.1f}%"
                    ),
                    "normalized_score": round(contrib, 4),
                    "confidence_contribution": round(contrib, 4),
                    "limitations": [
                        "Heavy sharpening, artistic filters, or JPEG compression artefacts "
                        "produce elevated noise signatures that may appear as false positives.",
                        "Small images (< 200px) may not provide enough blocks for reliable statistics.",
                        "Camera models with high ISO produce non-uniform noise by design.",
                    ],
                    "metadata": {
                        "region_std": round(reg_mean_std, 2),
                        "image_median_std": round(med, 2),
                        "mad": round(mad, 2),
                        "ratio": ratio,
                        "is_unreliable": is_unreliable,
                    },
                }],
                "annotation": {"x": x_norm, "y": y_norm, "w": w_norm, "h": h_norm},
            })

        return WorkerResult(
            name="noise",
            label="Noise Residual Analysis",
            score=min(score, 1.0),
            weight=BASE_WEIGHT,
            regions=regions,
            findings=findings,
            status="ok",
            elapsed=time.perf_counter() - t0,
            metadata={
                "image_median_std": round(med, 2),
                "mad": round(mad, 2),
                "is_unreliable": is_unreliable,
                "outlier_block_count": len(outlier_set),
                "total_blocks": total_blocks,
            },
        )

    except Exception as exc:
        return WorkerResult(
            name="noise", label="Noise Residual Analysis",
            score=0.0, weight=BASE_WEIGHT,
            regions=[], findings=[],
            status="error", elapsed=time.perf_counter() - t0,
            metadata={"error": str(exc)},
        )
