"""
JPEG ghost (double-compression) detection worker.

The JPEG ghost algorithm exploits the fact that each JPEG compression
quality level produces a characteristic quantisation grid. If content
was previously saved at quality Q* and then composited into an image
re-saved at quality Q, the ghosted region will produce LOWER
reconstruction error when re-compressed at Q* than when re-compressed
at Q.

Algorithm:
  1. Re-compress the full image at a sweep of quality levels (65, 75, 85, 92).
  2. For each quality q, compute the per-pixel mean absolute difference
     from the original (D_q).
  3. For each 16×16 block, find the quality that minimises D_q
     (the "ghost quality").
  4. If the dominant ghost quality for a contiguous cluster of blocks
     differs from the majority ghost quality across the image, that
     cluster is flagged as a potential splice.

Only meaningful on JPEG source files; PNG / TIFF images are skipped.
"""
from __future__ import annotations

import io
import time

import numpy as np
from PIL import Image

from workers.base import Region, WorkerResult

_GHOST_QUALITIES = [65, 75, 85, 92]
_BLOCK           = 16
_MIN_AREA_PCT    = 0.03   # cluster must cover ≥ 3% of blocks to be reported
BASE_WEIGHT      = 0.85


def _recompressed_diff(orig_arr: np.ndarray, quality: int) -> np.ndarray:
    """Mean absolute error between orig and JPEG-recompressed at `quality`."""
    orig_pil = Image.fromarray(orig_arr.astype(np.uint8))
    buf = io.BytesIO()
    orig_pil.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    rec = np.array(Image.open(buf).convert("RGB"), dtype=np.float32)
    return np.mean(np.abs(orig_arr.astype(np.float32) - rec), axis=2)


def _block_ghost_map(diff_maps: list[np.ndarray],
                     block: int = _BLOCK) -> np.ndarray:
    """
    For each block, return the index of the quality level that gives
    the minimum reconstruction error.  Shape: (rows, cols).
    """
    h, w = diff_maps[0].shape
    rows, cols = h // block, w // block
    ghost_map = np.zeros((rows, cols), dtype=np.int8)

    for r in range(rows):
        for c in range(cols):
            block_errs = [
                float(np.mean(dm[r*block:(r+1)*block, c*block:(c+1)*block]))
                for dm in diff_maps
            ]
            ghost_map[r, c] = int(np.argmin(block_errs))

    return ghost_map


def _cluster_ghost_regions(ghost_map: np.ndarray,
                            majority_idx: int,
                            block: int, img_w: int, img_h: int
                            ) -> list[dict]:
    """
    BFS-cluster blocks whose ghost quality index differs from the
    image-wide majority.  Returns normalized region dicts.
    """
    rows, cols = ghost_map.shape
    minority_set = {
        (r, c)
        for r in range(rows) for c in range(cols)
        if ghost_map[r, c] != majority_idx
    }
    total_blocks = rows * cols

    visited: set[tuple[int, int]] = set()
    results: list[dict] = []

    for start in minority_set:
        if start in visited:
            continue
        queue = [start]
        comp: list[tuple[int, int]] = []
        while queue:
            node = queue.pop()
            if node in visited:
                continue
            visited.add(node)
            comp.append(node)
            nr, nc = node
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nb = (nr + dr, nc + dc)
                    if nb in minority_set and nb not in visited:
                        queue.append(nb)

        area_frac = len(comp) / max(total_blocks, 1)
        if area_frac < _MIN_AREA_PCT:
            continue

        rs = [p[0] for p in comp]
        cs = [p[1] for p in comp]
        rmin, rmax = min(rs), max(rs)
        cmin, cmax = min(cs), max(cs)

        results.append({
            "x": round(cmin * block / img_w, 4),
            "y": round(rmin * block / img_h, 4),
            "w": round((cmax - cmin + 1) * block / img_w, 4),
            "h": round((rmax - rmin + 1) * block / img_h, 4),
            "area_frac": round(area_frac, 4),
            "ghost_q_idx": int(ghost_map[rs[0], cs[0]]),
        })

    results.sort(key=lambda r: -r["area_frac"])
    return results[:4]


def run(file_path: str, orig_rgb: Image.Image, is_jpeg: bool) -> WorkerResult:
    t0 = time.perf_counter()

    # Only meaningful for JPEG sources
    if not is_jpeg:
        return WorkerResult(
            name="dct_ghost", label="JPEG Ghost Detection",
            score=0.0, weight=0.0,   # zero weight so fusion ignores it
            regions=[], findings=[],
            status="skipped", elapsed=time.perf_counter() - t0,
            metadata={"reason": "non-JPEG source"},
        )

    try:
        orig_arr = np.array(orig_rgb, dtype=np.float32)
        img_h, img_w = orig_arr.shape[:2]

        # Skip tiny images — not enough blocks for reliable statistics
        if img_w < 3 * _BLOCK * 4 or img_h < 3 * _BLOCK * 4:
            return WorkerResult(
                name="dct_ghost", label="JPEG Ghost Detection",
                score=0.0, weight=0.0,
                regions=[], findings=[],
                status="skipped", elapsed=time.perf_counter() - t0,
                metadata={"reason": "image too small"},
            )

        diff_maps = [_recompressed_diff(orig_arr, q) for q in _GHOST_QUALITIES]
        ghost_map = _block_ghost_map(diff_maps, _BLOCK)

        # Majority quality index across all blocks
        counts = np.bincount(ghost_map.flatten(), minlength=len(_GHOST_QUALITIES))
        majority_idx = int(np.argmax(counts))
        majority_q   = _GHOST_QUALITIES[majority_idx]

        minority_fraction = 1.0 - counts[majority_idx] / max(ghost_map.size, 1)

        # No meaningful ghost signal
        if minority_fraction < _MIN_AREA_PCT:
            return WorkerResult(
                name="dct_ghost", label="JPEG Ghost Detection",
                score=0.0, weight=BASE_WEIGHT,
                regions=[], findings=[],
                status="ok", elapsed=time.perf_counter() - t0,
                metadata={
                    "majority_quality": majority_q,
                    "minority_fraction": round(minority_fraction, 4),
                },
            )

        ghost_regions = _cluster_ghost_regions(
            ghost_map, majority_idx, _BLOCK, img_w, img_h
        )
        if not ghost_regions:
            return WorkerResult(
                name="dct_ghost", label="JPEG Ghost Detection",
                score=0.0, weight=BASE_WEIGHT,
                regions=[], findings=[],
                status="ok", elapsed=time.perf_counter() - t0,
                metadata={"majority_quality": majority_q},
            )

        score = 0.0
        regions: list[Region] = []
        findings: list[dict] = []

        for i, gr in enumerate(ghost_regions):
            ghost_q = _GHOST_QUALITIES[gr["ghost_q_idx"]]
            contrib = (0.32 if i == 0 else 0.12)
            score += contrib

            regions.append(Region(
                x=gr["x"], y=gr["y"], w=gr["w"], h=gr["h"],
                score=round(min(gr["area_frac"] / 0.3, 1.0), 3),
            ))
            findings.append({
                "id": None,
                "severity": "high" if i == 0 else "medium",
                "title": f"JPEG ghost detected (region {i+1})",
                "description": (
                    f"This region minimises reconstruction error at JPEG quality {ghost_q}, "
                    f"while the image majority reconstructs best at quality {majority_q}. "
                    "A JPEG ghost occurs when content is copied from an image previously "
                    "saved at a different compression quality — strongly indicative of "
                    "content from a different source."
                ),
                "meta": [
                    "JPEG GHOST",
                    f"REGION GHOST Q: {ghost_q}",
                    f"IMAGE Q: {majority_q}",
                    f"AREA: {gr['area_frac']*100:.1f}%",
                    "DOUBLE COMPRESSION",
                ],
                "evidence": [{
                    "method": f"JPEG ghost sweep (Q={_GHOST_QUALITIES}) — block-level argmin",
                    "signal": (
                        f"region ghost quality {ghost_q} vs majority {majority_q}, "
                        f"area {gr['area_frac']*100:.1f}%"
                    ),
                    "normalized_score": round(contrib, 4),
                    "confidence_contribution": round(contrib, 4),
                    "limitations": [
                        "JPEG ghost analysis requires a genuine JPEG source; "
                        "re-saved or converted images may produce artefacts.",
                        "Very small regions (< 3% area) are filtered as noise.",
                        "High-frequency content may produce ghost artefacts near Q-level boundaries.",
                    ],
                    "metadata": {
                        "region_ghost_q": ghost_q,
                        "majority_q": majority_q,
                        "area_frac": gr["area_frac"],
                        "minority_fraction": round(minority_fraction, 4),
                    },
                }],
                "annotation": {
                    "x": gr["x"], "y": gr["y"], "w": gr["w"], "h": gr["h"]
                },
            })

        return WorkerResult(
            name="dct_ghost",
            label="JPEG Ghost Detection",
            score=min(score, 1.0),
            weight=BASE_WEIGHT,
            regions=regions,
            findings=findings,
            status="ok",
            elapsed=time.perf_counter() - t0,
            metadata={
                "majority_quality": majority_q,
                "minority_fraction": round(minority_fraction, 4),
                "ghost_qualities_sweep": _GHOST_QUALITIES,
            },
        )

    except Exception as exc:
        return WorkerResult(
            name="dct_ghost", label="JPEG Ghost Detection",
            score=0.0, weight=BASE_WEIGHT,
            regions=[], findings=[],
            status="error", elapsed=time.perf_counter() - t0,
            metadata={"error": str(exc)},
        )
