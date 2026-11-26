"""
Parallel forensic ensemble for image analysis — Veritas v3.

Runs five independent workers concurrently via ThreadPoolExecutor,
then fuses their results using:

  1. Dynamic weighting — file-type and image-characteristic adjustments.
  2. Weighted sum — normalised score contribution per active worker.
  3. Spatial consensus bonus — IoU overlap between worker region outputs;
       IoU > 0.7 → +15% bonus, 0.4–0.7 → +7%.
  4. Fallback — if a worker times out or crashes, it is excluded and the
       remaining weights are re-normalised automatically.
  5. Perceptual-hash in-process cache — 1-hour TTL, 200-entry LRU.

Scoring caps:
  - Single strong signal  → max 54% (uncertain)
  - Two+ independent signals → up to 96% (tampered)
"""
from __future__ import annotations

import io
import os
import sys
import time
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout, as_completed
from typing import Callable
from uuid import uuid4

import numpy as np
from PIL import Image

# Ensure backend/ is on path when running tests directly
sys.path.insert(0, os.path.dirname(__file__))

from workers.base import Region, WorkerResult
import workers.ela        as _ela
import workers.metadata   as _meta
import workers.noise      as _noise
import workers.dct_ghost  as _dct
import workers.copy_move  as _cm
from schema import ANALYZER_LIMITATIONS

_MAX_ANALYSIS_DIMENSION = 1600

# ── Perceptual-hash cache ─────────────────────────────────────────────────────
try:
    import imagehash
    HAS_IMAGEHASH = True
except ImportError:
    HAS_IMAGEHASH = False

_PHASH_TTL   = 3600          # 1 hour
_PHASH_MAX   = 200           # LRU eviction limit
_phash_cache: OrderedDict[str, tuple[float, dict]] = OrderedDict()
_phash_lock  = threading.Lock()


def _phash(img: Image.Image) -> str | None:
    if not HAS_IMAGEHASH:
        return None
    try:
        return str(imagehash.phash(img, hash_size=12))
    except Exception:
        return None


def _cache_get(key: str) -> dict | None:
    with _phash_lock:
        entry = _phash_cache.get(key)
        if entry is None:
            return None
        ts, result = entry
        if time.time() - ts > _PHASH_TTL:
            del _phash_cache[key]
            return None
        _phash_cache.move_to_end(key)
        return result


def _cache_put(key: str, result: dict) -> None:
    with _phash_lock:
        if len(_phash_cache) >= _PHASH_MAX:
            _phash_cache.popitem(last=False)
        _phash_cache[key] = (time.time(), result)


# ── IoU spatial consensus ─────────────────────────────────────────────────────

def _iou(a: Region, b: Region) -> float:
    """Intersection-over-Union for two normalised regions."""
    ax2, ay2 = a.x + a.w, a.y + a.h
    bx2, by2 = b.x + b.w, b.y + b.h
    ix1 = max(a.x, b.x); iy1 = max(a.y, b.y)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = (a.w * a.h) + (b.w * b.h) - inter
    return inter / max(union, 1e-9)


def _spatial_consensus_bonus(results: list[WorkerResult]) -> float:
    """
    Compute IoU between all pairs of worker region outputs.
    Return a bonus in [0, 0.15]:
      - max IoU > 0.70 → 0.15 (high spatial agreement)
      - max IoU 0.40–0.70 → 0.07 (partial overlap)
      - max IoU < 0.40 → 0.00
    """
    all_regions = [r for wr in results for r in wr.regions if wr.is_valid()]
    if len(all_regions) < 2:
        return 0.0

    max_iou = 0.0
    for i in range(len(all_regions)):
        for j in range(i + 1, len(all_regions)):
            v = _iou(all_regions[i], all_regions[j])
            if v > max_iou:
                max_iou = v

    if max_iou >= 0.70:
        return 0.15
    if max_iou >= 0.40:
        return 0.07
    return 0.00


# ── Dynamic weight adjustment ─────────────────────────────────────────────────

def _adjust_weights(results: list[WorkerResult], is_jpeg: bool, is_png: bool
                    ) -> dict[str, float]:
    """
    Apply file-type and image-characteristic weight adjustments.
    PNG screenshots → down-weight JPEG-specific workers.
    Non-JPEG → dct_ghost weight already 0 from worker; keep that.
    Returns {worker_name: effective_weight}.
    """
    weights: dict[str, float] = {r.name: r.weight for r in results}

    if is_png:
        # PNG is often a screenshot; JPEG compression workers are irrelevant
        weights["ela"]       = weights.get("ela", 1.0) * 0.4
        weights["dct_ghost"] = 0.0
    if not is_jpeg:
        weights["dct_ghost"] = 0.0

    return weights


# ── Fusion engine ─────────────────────────────────────────────────────────────

def _fuse(results: list[WorkerResult], is_jpeg: bool, is_png: bool
          ) -> tuple[float, dict]:
    """
    Weighted score fusion + IoU spatial consensus bonus.

    Normalisation: divide by the ACTIVE workers' weights only (workers that
    scored > 0).  This ensures a single strong signal is not buried by the
    zero-score majority; instead, zero-scoring workers abstain from the
    denominator.  Multiple agreeing signals naturally increase the denominator
    and pull the ratio up from the baseline.

    Returns (fused_score [0,1], diagnostics dict).
    """
    valid = [r for r in results if r.is_valid() and r.weight > 0]
    if not valid:
        return 0.0, {"error": "all workers failed"}

    weights = _adjust_weights(valid, is_jpeg, is_png)

    active = [r for r in valid if r.score > 0]

    # Weighted SUM (not weighted average) — each active worker contributes its
    # absolute evidence score multiplied by its reliability weight.
    # Zero-scoring workers abstain completely (do not pull the score down).
    # This mirrors the original additive scoring model in the single-tool path,
    # where evidence contributions are summed, not averaged.
    raw_evidence = sum(r.score * weights.get(r.name, r.weight) for r in active)
    iou_bonus    = _spatial_consensus_bonus(valid)
    fused        = min(raw_evidence + iou_bonus, 1.0)

    # Compute base_score (without iou) for diagnostics
    base_score = min(raw_evidence, 1.0)

    diagnostics = {
        "base_score":       round(base_score, 4),
        "iou_bonus":        round(iou_bonus, 4),
        "fused_score":      round(fused, 4),
        "active_workers":   [r.name for r in valid],
        "failed_workers":   [r.name for r in results if not r.is_valid()],
        "per_worker": {
            r.name: {
                "score":   round(r.score, 4),
                "weight":  round(weights.get(r.name, r.weight), 4),
                "status":  r.status,
                "elapsed": round(r.elapsed, 2),
                "regions": len(r.regions),
            }
            for r in results
        },
    }
    return fused, diagnostics


# ── Heatmap generation ────────────────────────────────────────────────────────

def _build_heatmap(orig_rgb: Image.Image,
                   ela_result: WorkerResult,
                   outputs_dir: str) -> str:
    """
    Composites an orange ELA heatmap over the original image.
    Falls back to a plain copy if ELA failed.
    Returns the output filename (hex32.png).
    """
    ela_img = ela_result.metadata.get("ela_image") if ela_result else None

    if ela_img is not None:
        ela_colored = ela_img.convert("RGBA")
        r_ch, g_ch, b_ch, _ = ela_colored.split()
        overlay = Image.merge("RGBA", [b_ch, r_ch, g_ch,
                                        Image.new("L", ela_img.size, 70)])
        blended = Image.alpha_composite(orig_rgb.convert("RGBA"), overlay)
        out = blended.convert("RGB")
    else:
        out = orig_rgb

    fname = f"{uuid4().hex}.png"
    out.save(os.path.join(outputs_dir, fname), "PNG")
    return fname


def _bounded_rgb(img: Image.Image) -> tuple[Image.Image, bool]:
    """
    Return an RGB copy capped to a predictable working size.

    The ensemble creates multiple numpy arrays concurrently, so very large
    camera images can exhaust small VPS memory if analyzed at native size.
    """
    rgb = img.convert("RGB")
    if max(rgb.size) <= _MAX_ANALYSIS_DIMENSION:
        return rgb, False

    resized = rgb.copy()
    resized.thumbnail(
        (_MAX_ANALYSIS_DIMENSION, _MAX_ANALYSIS_DIMENSION),
        Image.Resampling.LANCZOS,
    )
    return resized, True


# ── Worker timeout wrapper ────────────────────────────────────────────────────

_WORKER_TIMEOUT = 28   # seconds; leaves margin under the 30s API timeout


def _run_with_timeout(fn: Callable, timeout: float) -> WorkerResult:
    """Run fn() in a thread and return its result, or a timeout WorkerResult."""
    result_holder: list[WorkerResult] = []
    error_holder:  list[Exception]    = []

    def _target():
        try:
            result_holder.append(fn())
        except Exception as exc:
            error_holder.append(exc)

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t.join(timeout=timeout)

    if t.is_alive():
        # Thread still running — return synthetic timeout result
        # (Thread cannot be truly killed; it will complete eventually
        # but we don't block on it.)
        name = getattr(fn, "__name__", "unknown")
        return WorkerResult(
            name=name, label=name,
            score=0.0, weight=0.0,   # excluded from fusion
            regions=[], findings=[],
            status="timeout",
            metadata={"timeout_seconds": timeout},
        )

    if error_holder:
        return WorkerResult(
            name="unknown", label="unknown",
            score=0.0, weight=0.0,
            regions=[], findings=[],
            status="error",
            metadata={"error": str(error_holder[0])},
        )

    return result_holder[0]


# ── Main ensemble entry point ─────────────────────────────────────────────────

def run_ensemble(file_path: str, outputs_dir: str) -> dict:
    """
    Orchestrates the five forensic workers in parallel and returns a
    fully-assembled result dict compatible with the existing API schema.
    """
    t_total = time.perf_counter()

    img = Image.open(file_path)
    orig_rgb, resized_for_analysis = _bounded_rgb(img)
    iw, ih = orig_rgb.size

    # ── Detect file type ──────────────────────────────────────────────────────
    with open(file_path, "rb") as f:
        header = f.read(4)
    is_jpeg = header[:3] == b"\xff\xd8\xff"
    is_png  = header[:4] == b"\x89PNG"

    # ── Perceptual-hash cache lookup ──────────────────────────────────────────
    ph_key = _phash(orig_rgb)
    cache_key = f"{ph_key}:{outputs_dir}" if ph_key else None
    if cache_key:
        cached = _cache_get(cache_key)
        if cached is not None:
            cached["_cache_hit"] = True
            return cached

    # ── Define worker lambdas ─────────────────────────────────────────────────
    worker_fns: list[Callable[[], WorkerResult]] = [
        lambda: _ela.run(file_path, orig_rgb, is_jpeg),
        lambda: _meta.run(file_path, is_jpeg),
        lambda: _noise.run(file_path, orig_rgb, is_jpeg),
        lambda: _dct.run(file_path, orig_rgb, is_jpeg),
        lambda: _cm.run(file_path, orig_rgb, is_jpeg),
    ]
    worker_names = ["ela", "metadata", "noise", "dct_ghost", "copy_move"]

    # ── Parallel execution ────────────────────────────────────────────────────
    results: list[WorkerResult] = [None] * len(worker_fns)   # type: ignore

    with ThreadPoolExecutor(max_workers=5) as pool:
        future_map = {pool.submit(fn): i for i, fn in enumerate(worker_fns)}
        for future in as_completed(future_map, timeout=_WORKER_TIMEOUT + 2):
            idx = future_map[future]
            try:
                results[idx] = future.result(timeout=0.1)
            except Exception as exc:
                results[idx] = WorkerResult(
                    name=worker_names[idx], label=worker_names[idx],
                    score=0.0, weight=0.0,
                    regions=[], findings=[],
                    status="error",
                    metadata={"error": str(exc)},
                )

    # Fill any None slots (shouldn't happen, but be safe)
    for i, r in enumerate(results):
        if r is None:
            results[i] = WorkerResult(
                name=worker_names[i], label=worker_names[i],
                score=0.0, weight=0.0,
                regions=[], findings=[],
                status="timeout",
            )

    # ── Fuse scores ───────────────────────────────────────────────────────────
    fused_score, diagnostics = _fuse(results, is_jpeg, is_png)

    # ── Assemble findings & annotations ──────────────────────────────────────
    all_findings: list[dict] = []
    all_annotations: list[dict] = []
    finding_id = 1
    pixel_anomalies = 0
    metadata_flags  = 0

    for wr in results:
        if not wr.is_valid():
            continue
        for f in wr.findings:
            f = dict(f)
            f["id"] = finding_id
            # Tag with originating worker
            f.setdefault("meta", [])
            f["meta"] = [f"SOURCE: {wr.label.upper()}"] + f["meta"]
            if f.get("annotation"):
                ann = dict(f["annotation"])
                ann["id"] = finding_id
                ann["severity"] = f.get("severity", "medium")
                ann["title"] = f.get("title", "")
                all_annotations.append(ann)
            all_findings.append(f)
            if wr.name in ("ela", "noise", "dct_ghost", "copy_move"):
                pixel_anomalies += 1
            if wr.name == "metadata":
                metadata_flags += 1
            finding_id += 1

    # ── Build heatmap ─────────────────────────────────────────────────────────
    ela_result = next((r for r in results if r.name == "ela"), None)
    img_filename = _build_heatmap(orig_rgb, ela_result, outputs_dir)
    page_aspect  = round(ih / iw, 4)

    # ── Verdict ───────────────────────────────────────────────────────────────
    from schema import compute_verdict
    verdict, confidence = compute_verdict(fused_score, ensemble=True)

    # ── Worker summary table (for report) ─────────────────────────────────────
    worker_summary = [
        {
            "tool":      wr.label,
            "status":    wr.status,
            "score_pct": round(wr.score * 100),
            "regions":   len(wr.regions),
            "weight":    round(diagnostics["per_worker"].get(
                             wr.name, {}).get("weight", wr.weight), 3),
            "elapsed_s": round(wr.elapsed, 2),
        }
        for wr in results
    ]

    result = {
        "filename_hint":      None,
        "analyzer_version":   "3.0.0-ensemble",
        "ensemble":           True,
        "metrics": {
            "pixel_anomalies":    pixel_anomalies,
            "font_shifts":        0,
            "metadata_flags":     metadata_flags,
            "compression_layers": len([r for r in results
                                       if r.name in ("ela", "dct_ghost")
                                       and r.score > 0]),
        },
        "confidence":         confidence,
        "verdict":            verdict,
        "findings":           all_findings,
        "annotations":        all_annotations,
        "worker_summary":     worker_summary,
        "fusion_diagnostics": diagnostics,
        "limitations": ANALYZER_LIMITATIONS + [
            "Ensemble scores are calibrated heuristics, not probabilistic ground-truth.",
            "ELA uses JPEG re-compression at Q=90; results vary with source compression.",
            "Copy-move detection downsamples images > 800px and may miss small clones.",
            "JPEG ghost analysis requires a genuine JPEG source to be meaningful.",
            "Noise analysis is less reliable on heavily-filtered or high-ISO images.",
        ] + (
            [f"Large image was resized to max {_MAX_ANALYSIS_DIMENSION}px for memory-safe analysis."]
            if resized_for_analysis else []
        ),
        "page_image_filename": img_filename,
        "page_aspect":         page_aspect,
        "total_elapsed_s":     round(time.perf_counter() - t_total, 2),
    }

    if ph_key:
        _cache_put(cache_key, result)

    return result
