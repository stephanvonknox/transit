"""
Copy-move (clone region) detection worker.

Detects regions within an image that have been duplicated elsewhere —
the classic "clone stamp" or copy-paste manipulation.

Algorithm (block-hash matching):
  1. Divide the image into overlapping 32×32 blocks (stride=16).
  2. Compute a 64-bit difference hash (dHash) for each block.
  3. Group blocks whose hashes differ by ≤ MAX_HAMMING bits.
  4. Discard pairs that are spatially adjacent (≤ MIN_DISTANCE px) —
     they are likely natural repetition (sky, grass, brick).
  5. Cluster matching non-adjacent block pairs → clone regions.

Computational guard: images wider/taller than MAX_DIM are downsampled
to keep processing within the 30-second worker timeout.
"""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
from PIL import Image

from workers.base import Region, WorkerResult

BLOCK_SIZE    = 32
STRIDE        = 16
HASH_SIZE     = 8          # dHash grid: (HASH_SIZE+1) × HASH_SIZE
MAX_HAMMING   = 4          # bits — two blocks are "similar" if diff ≤ this
MIN_DISTANCE  = 60         # pixels — pairs closer than this are ignored
MIN_AREA_PCT  = 0.01       # minimum cluster coverage to report
MAX_DIM       = 800        # longest dimension before downsampling
MAX_BLOCKS    = 6000       # hard cap on block count for performance
BASE_WEIGHT   = 0.95       # high weight — clone detection is very specific


def _dhash(block_gray: np.ndarray, size: int = HASH_SIZE) -> int:
    """64-bit dHash: resize to (size+1)×size, compare adjacent columns."""
    pil = Image.fromarray(block_gray.astype(np.uint8)).resize(
        (size + 1, size), Image.LANCZOS
    )
    arr = np.array(pil, dtype=np.uint8)
    bits = arr[:, 1:] > arr[:, :-1]   # shape: (size, size)
    h = 0
    for bit in bits.flatten():
        h = (h << 1) | int(bit)
    return h


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def _block_center(r: int, c: int, stride: int = STRIDE,
                  block: int = BLOCK_SIZE) -> tuple[float, float]:
    """Pixel centre of block (r, c)."""
    return (c * stride + block / 2, r * stride + block / 2)


def run(file_path: str, orig_rgb: Image.Image, is_jpeg: bool) -> WorkerResult:
    t0 = time.perf_counter()
    try:
        # Downsample large images for performance
        img = orig_rgb.convert("L")
        orig_w, orig_h = img.size
        scale = 1.0
        if max(orig_w, orig_h) > MAX_DIM:
            scale = MAX_DIM / max(orig_w, orig_h)
            new_w = int(orig_w * scale)
            new_h = int(orig_h * scale)
            img = img.resize((new_w, new_h), Image.LANCZOS)

        arr = np.array(img, dtype=np.uint8)
        h, w = arr.shape

        if w < BLOCK_SIZE * 4 or h < BLOCK_SIZE * 4:
            return WorkerResult(
                name="copy_move", label="Copy-Move Detection",
                score=0.0, weight=0.0,
                regions=[], findings=[],
                status="skipped", elapsed=time.perf_counter() - t0,
                metadata={"reason": "image too small"},
            )

        # ── Extract blocks ────────────────────────────────────────────────────
        blocks: list[tuple[int, int, int]] = []   # (row, col, hash)
        row_indices = range(0, h - BLOCK_SIZE, STRIDE)
        col_indices = range(0, w - BLOCK_SIZE, STRIDE)

        for r in row_indices:
            for c in col_indices:
                patch = arr[r:r + BLOCK_SIZE, c:c + BLOCK_SIZE]
                blocks.append((r, c, _dhash(patch)))
                if len(blocks) >= MAX_BLOCKS:
                    break
            if len(blocks) >= MAX_BLOCKS:
                break

        # ── Hash index: hash → list of (row, col) ────────────────────────────
        # Use exact match first (fast), then near-match (bit budget = MAX_HAMMING)
        hash_index: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for r, c, h_val in blocks:
            hash_index[h_val].append((r, c))

        # ── Find matching pairs (exact first for speed) ───────────────────────
        match_set: set[tuple[int, int, int, int]] = set()  # canonical pairs

        # Exact matches (hamming=0)
        for h_val, positions in hash_index.items():
            if len(positions) < 2:
                continue
            for i in range(len(positions)):
                for j in range(i + 1, len(positions)):
                    r1, c1 = positions[i]
                    r2, c2 = positions[j]
                    cx1, cy1 = _block_center(r1, c1)
                    cx2, cy2 = _block_center(r2, c2)
                    dist = ((cx1 - cx2)**2 + (cy1 - cy2)**2) ** 0.5
                    if dist >= MIN_DISTANCE:
                        # Canonical key preserves actual block coordinates
                        b1, b2 = (r1, c1), (r2, c2)
                        if b1 > b2:
                            b1, b2 = b2, b1
                        match_set.add((b1[0], b1[1], b2[0], b2[1]))

        # Near-matches (hamming ≤ MAX_HAMMING) — full O(n²) search.
        # Enabled when exact matches are sparse, capped at MAX_BLOCKS to stay fast.
        if len(match_set) < 30 and len(blocks) <= MAX_BLOCKS:
            all_hashes = list(blocks)
            n = len(all_hashes)
            for i in range(n):
                r1, c1, h1 = all_hashes[i]
                cx1, cy1 = _block_center(r1, c1)
                for j in range(i + 1, n):
                    r2, c2, h2 = all_hashes[j]
                    if _hamming(h1, h2) <= MAX_HAMMING:
                        cx2, cy2 = _block_center(r2, c2)
                        dist = ((cx1 - cx2)**2 + (cy1 - cy2)**2) ** 0.5
                        if dist >= MIN_DISTANCE:
                            key = (min(r1, r2), min(c1, c2),
                                   max(r1, r2), max(c1, c2))
                            match_set.add(key)

        if not match_set:
            return WorkerResult(
                name="copy_move", label="Copy-Move Detection",
                score=0.0, weight=BASE_WEIGHT,
                regions=[], findings=[],
                status="ok", elapsed=time.perf_counter() - t0,
                metadata={"blocks_processed": len(blocks)},
            )

        # ── Cluster source and destination blocks into spatial regions ─────────
        # Collect all involved block positions
        involved: set[tuple[int, int]] = set()
        for r1, c1, r2, c2 in match_set:
            involved.add((r1, c1))
            involved.add((r2, c2))

        total_blocks = len(blocks)
        visited: set[tuple[int, int]] = set()
        clusters: list[list[tuple[int, int]]] = []

        for start in involved:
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
                # Connect blocks within ±2 stride steps (blocks are STRIDE px apart)
                for dr in (-2 * STRIDE, -STRIDE, 0, STRIDE, 2 * STRIDE):
                    for dc in (-2 * STRIDE, -STRIDE, 0, STRIDE, 2 * STRIDE):
                        nb = (nr + dr, nc + dc)
                        if nb in involved and nb not in visited:
                            queue.append(nb)
            area_frac = len(comp) / max(total_blocks, 1)
            if area_frac >= MIN_AREA_PCT:
                clusters.append(comp)

        clusters.sort(key=lambda cl: -len(cl))
        clusters = clusters[:4]

        score = 0.0
        regions: list[Region] = []
        findings: list[dict] = []

        for i, cl in enumerate(clusters):
            rs = [p[0] for p in cl]
            cs = [p[1] for p in cl]
            rmin, rmax = min(rs), max(rs)
            cmin, cmax = min(cs), max(cs)
            area_frac = len(cl) / max(total_blocks, 1)

            # cmin/cmax/rmin/rmax are pixel positions of block starts
            x_px = cmin / scale
            y_px = rmin / scale
            w_px = (cmax - cmin + BLOCK_SIZE) / scale
            h_px = (rmax - rmin + BLOCK_SIZE) / scale

            x_norm = round(x_px / orig_w, 4)
            y_norm = round(y_px / orig_h, 4)
            w_norm = round(min(w_px / orig_w, 1.0 - x_norm), 4)
            h_norm = round(min(h_px / orig_h, 1.0 - y_norm), 4)

            contrib = (0.35 if i == 0 else 0.15)
            score += contrib

            regions.append(Region(x=x_norm, y=y_norm, w=w_norm, h=h_norm,
                                  score=round(min(area_frac / 0.15, 1.0), 3)))
            findings.append({
                "id": None,
                "severity": "high" if i == 0 else "medium",
                "title": f"Cloned region detected (region {i+1})",
                "description": (
                    f"Block-hash matching found {len(cl)} image blocks in this region "
                    "that are visually identical to blocks elsewhere in the image "
                    "(separated by ≥ 60 pixels). Intra-image duplication at this "
                    "scale is consistent with clone-stamp editing or region copy-paste."
                ),
                "meta": [
                    "COPY-MOVE",
                    f"MATCHING BLOCKS: {len(cl)}",
                    f"AREA: {area_frac*100:.1f}%",
                    "CLONE STAMP INDICATOR",
                ],
                "evidence": [{
                    "method": "dHash block matching (stride=16px, max hamming=4)",
                    "signal": (
                        f"{len(match_set)} matching block pairs, "
                        f"{len(cl)} blocks in this cluster"
                    ),
                    "normalized_score": round(contrib, 4),
                    "confidence_contribution": round(contrib, 4),
                    "limitations": [
                        "Natural repetitive textures (sky, brickwork, fabric) can produce false positives.",
                        "Downsampling to 800px before analysis may miss very small cloned areas.",
                        "Near-identical blocks that are close together (< 60px) are not reported "
                        "to reduce noise from JPEG block artefacts.",
                    ],
                    "metadata": {
                        "match_pairs": len(match_set),
                        "cluster_blocks": len(cl),
                        "area_frac": round(area_frac, 4),
                        "scale_factor": round(scale, 3),
                    },
                }],
                "annotation": {
                    "x": x_norm, "y": y_norm, "w": w_norm, "h": h_norm
                },
            })

        return WorkerResult(
            name="copy_move",
            label="Copy-Move Detection",
            score=min(score, 1.0),
            weight=BASE_WEIGHT,
            regions=regions,
            findings=findings,
            status="ok",
            elapsed=time.perf_counter() - t0,
            metadata={
                "blocks_processed": len(blocks),
                "match_pairs": len(match_set),
                "scale_factor": round(scale, 3),
            },
        )

    except Exception as exc:
        return WorkerResult(
            name="copy_move", label="Copy-Move Detection",
            score=0.0, weight=BASE_WEIGHT,
            regions=[], findings=[],
            status="error", elapsed=time.perf_counter() - t0,
            metadata={"error": str(exc)},
        )
