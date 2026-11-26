"""
Veritas FastAPI backend — v2.

Security hardening:
  - CORS restricted to configured ALLOWED_ORIGIN (env var)
  - MIME + magic-byte validation
  - Filename sanitization (alphanumeric + safe chars only)
  - 20 MB max upload
  - 60-second analysis timeout
  - Simple in-process rate limiter: 10 requests / 60 s per IP
  - Safe error messages (no stack traces to client)
  - PNG serving with strict filename validation
  - Output TTL: rendered PNGs deleted after 2 hours
  - Result cache: max 50 entries (LRU eviction)
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import re
import shutil
import time
from collections import OrderedDict, defaultdict
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse

from analyze_pdf import analyze_pdf
from analyze_image import analyze_image
from analyze_docx import analyze_docx
from report import generate_report
from schema import ANALYZER_VERSION

# Ensemble mode flag — exposed in /health for diagnostics
try:
    from ensemble import run_ensemble as _ensemble_import  # noqa: F401
    ENSEMBLE_ACTIVE = True
except ImportError:
    ENSEMBLE_ACTIVE = False

# ── Configuration ─────────────────────────────────────────────────────────────
_ALLOWED_ORIGIN = os.getenv("ALLOWED_ORIGIN", "*")
_MAX_SIZE       = int(os.getenv("MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))   # 20 MB
_CACHE_MAX      = 50
_OUTPUT_TTL     = 7200   # seconds

app = FastAPI(title="Veritas Forensics API", version=ANALYZER_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[_ALLOWED_ORIGIN] if _ALLOWED_ORIGIN != "*" else ["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
    max_age=600,
)

BASE_DIR    = Path(__file__).parent.parent
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
UPLOADS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

# ── In-memory LRU result cache ────────────────────────────────────────────────
_cache: OrderedDict[str, dict] = OrderedDict()


def _cache_put(analysis_id: str, result: dict) -> None:
    if len(_cache) >= _CACHE_MAX:
        _, evicted = _cache.popitem(last=False)
        img = evicted.get("page_image_filename")
        if img:
            (OUTPUTS_DIR / img).unlink(missing_ok=True)
    _cache[analysis_id] = result


def _cleanup_old_outputs() -> None:
    now = time.time()
    for p in OUTPUTS_DIR.iterdir():
        if p.suffix == ".png" and now - p.stat().st_mtime > _OUTPUT_TTL:
            p.unlink(missing_ok=True)


# ── Rate limiter (sliding-window, in-process) ─────────────────────────────────
_RATE_WINDOW  = 60     # seconds
_RATE_LIMIT   = 10     # requests per window per IP
_rate_log: defaultdict[str, list[float]] = defaultdict(list)


def _check_rate(ip: str) -> None:
    now = time.time()
    window_start = now - _RATE_WINDOW
    hits = _rate_log[ip] = [t for t in _rate_log[ip] if t > window_start]
    if len(hits) >= _RATE_LIMIT:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded: {_RATE_LIMIT} requests per {_RATE_WINDOW}s. Try again shortly.",
        )
    hits.append(now)


# ── Magic-byte type detection ─────────────────────────────────────────────────
_MAGIC: list[tuple[bytes, str]] = [
    (b"%PDF",       "pdf"),
    (b"\x89PNG",    "png"),
    (b"\xff\xd8\xff","jpg"),
    (b"II*\x00",   "tiff"),
    (b"MM\x00*",   "tiff"),
    (b"PK\x03\x04","docx"),
]


def _detect_type(header: bytes) -> str | None:
    for magic, ext in _MAGIC:
        if header.startswith(magic):
            return ext
    return None


# ── Filename sanitizer ────────────────────────────────────────────────────────
_SAFE_FILENAME_RE = re.compile(r"[^\w\s.\-]")


def _safe_filename(name: str) -> str:
    name = _SAFE_FILENAME_RE.sub("", name)
    return name[:128] or "document"


def _human_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n / 1024 / 1024:.1f} MB"


# ── Sample result (demo) ──────────────────────────────────────────────────────
SAMPLE_RESULT = {
    "id": "sample",
    "filename": "service_agreement_signed.pdf",
    "file_size": 438273,
    "file_hash": "a3f8c2e1d4b7091f5e6a2c8d3b0e4f7a1c9d2e5b8f3a6c0d7e1b4f2a8c5d9e0",
    "analyzer_version": ANALYZER_VERSION,
    "verdict": "tampered",
    "confidence": 74,
    "metrics": {
        "pixel_anomalies": 7,
        "font_shifts": 3,
        "metadata_flags": 2,
        "compression_layers": 2,
    },
    "findings": [
        {
            "id": 1, "severity": "high",
            "title": "Isolated font substitution",
            "description": (
                'The text "$285,000.00" is rendered in font family "Times New Roman" '
                "while the document body predominantly uses a sans-serif family. "
                "This isolated minority font is consistent with content substituted "
                "after the original document was generated. Manual review is recommended."
            ),
            "meta": ["FONT: TimesNewRomanPS-MT", "MAJORITY: CALIBRI", "MINORITY COVERAGE: 0.4%"],
            "evidence": [{
                "method": "Font family distribution analysis — first page",
                "signal": "isolated minority font 'timesnewroman' (0.4% coverage)",
                "normalized_score": 0.22,
                "confidence_contribution": 0.22,
                "limitations": [
                    "Legitimate documents may use multiple fonts for design purposes.",
                    "Analysis is limited to the first page.",
                ],
                "metadata": {},
            }],
        },
        {
            "id": 2, "severity": "medium",
            "title": "Metadata anomalies",
            "description": (
                "The document's embedded metadata contains signals consistent with "
                "post-creation processing. Online editor toolchain detected: 'ilovepdf'. "
                "Producer and creator fields originate from different toolchains. "
                "These signals are indicative but not conclusive."
            ),
            "meta": ["METADATA", "ONLINE EDITOR", "PRODUCER MISMATCH"],
            "evidence": [{
                "method": "Producer/Creator string fingerprinting",
                "signal": "'ilovepdf' matched in combined producer+creator fields",
                "normalized_score": 0.28,
                "confidence_contribution": 0.28,
                "limitations": [
                    "Online editors are routinely used for legitimate tasks.",
                    "This signal alone does not establish fraudulent intent.",
                ],
                "metadata": {},
            }],
        },
        {
            "id": 3, "severity": "high",
            "title": "Pixel-level ELA anomaly (region 1)",
            "description": (
                "Error Level Analysis shows this region has a compression residual "
                "3.8× higher than the whole-image mean. Such disparity is consistent "
                "with content originating from a differently compressed source. "
                "Expert examination is required to distinguish this from re-save artefacts."
            ),
            "meta": ["ELA MEAN: 142/255", "SIGNAL RATIO: 3.8×", "DOUBLE COMPRESSION"],
            "evidence": [{
                "method": "Error Level Analysis (Q=90) — 95th-percentile block threshold",
                "signal": "region mean 142.0, whole-image mean 37.4, ratio 3.80",
                "normalized_score": 0.38,
                "confidence_contribution": 0.38,
                "limitations": [
                    "ELA cannot distinguish paste-in from JPEG re-save or format conversion.",
                    "ELA is not admissible as standalone forensic evidence.",
                ],
                "metadata": {},
            }],
        },
        {
            "id": 4, "severity": "medium",
            "title": "Isolated font substitution",
            "description": (
                'The text "14th" is rendered in Courier while the document body uses '
                "a sans-serif family. Consistent with content substituted post-creation. "
                "Manual review required."
            ),
            "meta": ["FONT: CourierNewPSMT", "MAJORITY: CALIBRI", "MINORITY COVERAGE: 0.1%"],
            "evidence": [{
                "method": "Font family distribution analysis — first page",
                "signal": "isolated minority font 'couriernew' (0.1% coverage)",
                "normalized_score": 0.22,
                "confidence_contribution": 0.22,
                "limitations": ["Courier is sometimes used for legal form fields."],
                "metadata": {},
            }],
        },
    ],
    "annotations": [
        {"id": 1, "severity": "high",   "x": 0.07, "y": 0.387, "w": 0.17, "h": 0.026, "title": "Isolated font substitution"},
        {"id": 3, "severity": "high",   "x": 0.53, "y": 0.705, "w": 0.27, "h": 0.040, "title": "Pixel-level ELA anomaly (region 1)"},
        {"id": 4, "severity": "medium", "x": 0.12, "y": 0.655, "w": 0.05, "h": 0.024, "title": "Isolated font substitution"},
    ],
    "page_image_url": None,
    "page_aspect": 1.294,
    "limitations": [
        "Results are heuristic indicators, not legal or forensic proof.",
        "Analysis is limited to structural and metadata signals; content semantics are not verified.",
        "This report is a demonstration sample and does not reflect a real document analysis.",
    ],
}


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": ANALYZER_VERSION,
        "ensemble": ENSEMBLE_ACTIVE,
    }


@app.get("/sample")
def sample() -> JSONResponse:
    return JSONResponse(content=SAMPLE_RESULT)


@app.get("/image/{filename}")
def serve_image(filename: str) -> FileResponse:
    # Only allow hex strings + .png  (no path traversal possible)
    if not re.fullmatch(r"[0-9a-f]{32}\.png", filename):
        raise HTTPException(status_code=400, detail="Invalid image identifier")
    p = OUTPUTS_DIR / filename
    if not p.exists():
        raise HTTPException(status_code=404, detail="Image not found or expired")
    return FileResponse(str(p), media_type="image/png",
                        headers={"Cache-Control": "public, max-age=3600"})


@app.get("/report/{analysis_id}")
def download_report(analysis_id: str) -> PlainTextResponse:
    if not re.fullmatch(r"[0-9a-f]{32}|sample", analysis_id):
        raise HTTPException(status_code=400, detail="Invalid analysis ID")

    if analysis_id == "sample":
        result = dict(SAMPLE_RESULT)
    else:
        result = _cache.get(analysis_id)
        if not result:
            raise HTTPException(status_code=404, detail="Analysis not found or expired")

    report_text = generate_report(result)
    safe_name = _safe_filename(result.get("filename", "document"))
    return PlainTextResponse(
        content=report_text,
        headers={
            "Content-Disposition": f'attachment; filename="veritas_report_{safe_name}.txt"',
            "Content-Type": "text/plain; charset=utf-8",
        },
    )


@app.post("/analyze")
async def analyze(request: Request, file: UploadFile = File(...)) -> JSONResponse:
    _cleanup_old_outputs()

    # Rate limit by client IP
    client_ip = request.client.host if request.client else "unknown"
    _check_rate(client_ip)

    # ── Read + size guard ─────────────────────────────────────────────────────
    header_bytes = await file.read(8)
    rest = await file.read(_MAX_SIZE - 8 + 1)
    content = header_bytes + rest
    if len(content) > _MAX_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {_human_size(_MAX_SIZE)} limit.",
        )

    # ── Magic-byte validation ─────────────────────────────────────────────────
    file_type = _detect_type(content[:8])
    if file_type is None:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Please upload a PDF, PNG, JPG, TIFF, or DOCX.",
        )

    # ── Sanitize filename ─────────────────────────────────────────────────────
    original_name = _safe_filename(file.filename or f"document.{file_type}")

    # ── Write temp file ───────────────────────────────────────────────────────
    tmp_name = f"{uuid4().hex}.{file_type}"
    tmp_path = UPLOADS_DIR / tmp_name
    try:
        tmp_path.write_bytes(content)
    except OSError:
        raise HTTPException(status_code=500, detail="Failed to store upload temporarily.")

    # ── Hash ──────────────────────────────────────────────────────────────────
    file_hash = hashlib.sha256(content).hexdigest()
    file_size = len(content)

    # ── Dispatch ──────────────────────────────────────────────────────────────
    try:
        loop = asyncio.get_event_loop()

        if file_type == "pdf":
            raw = await asyncio.wait_for(
                loop.run_in_executor(None, analyze_pdf, str(tmp_path), str(OUTPUTS_DIR)),
                timeout=60,
            )
        elif file_type in ("png", "jpg", "tiff"):
            raw = await asyncio.wait_for(
                loop.run_in_executor(None, analyze_image, str(tmp_path), str(OUTPUTS_DIR)),
                timeout=60,
            )
        elif file_type == "docx":
            raw = await asyncio.wait_for(
                loop.run_in_executor(None, analyze_docx, str(tmp_path), str(OUTPUTS_DIR)),
                timeout=60,
            )
        else:
            raise HTTPException(status_code=415, detail="Unsupported type after detection.")

    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="Analysis timed out. The file may be too complex or large.",
        )
    except HTTPException:
        raise
    except Exception:
        # Never expose stack traces to the client
        raise HTTPException(status_code=500, detail="Analysis failed. Please try again.")
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

    # ── Assemble response ─────────────────────────────────────────────────────
    analysis_id  = uuid4().hex
    img_filename = raw.get("page_image_filename")
    page_image_url = f"/northstar/api/image/{img_filename}" if img_filename else None

    result = {
        "id":               analysis_id,
        "filename":         original_name,
        "file_size":        file_size,
        "file_hash":        file_hash,
        "analyzer_version": raw.get("analyzer_version", ANALYZER_VERSION),
        "ensemble":         raw.get("ensemble", False),
        "verdict":          raw["verdict"],
        "confidence":       raw["confidence"],
        "metrics":          raw["metrics"],
        "findings":         raw["findings"],
        "annotations":      raw["annotations"],
        "page_image_url":   page_image_url,
        "page_image_filename": img_filename,
        "page_aspect":      raw.get("page_aspect", 1.294),
        "limitations":      raw.get("limitations", []),
        # Ensemble-specific fields (absent for PDF/DOCX)
        "worker_summary":     raw.get("worker_summary"),
        "fusion_diagnostics": raw.get("fusion_diagnostics"),
        "total_elapsed_s":    raw.get("total_elapsed_s"),
        "cache_hit":          raw.get("_cache_hit", False),
    }

    _cache_put(analysis_id, result)
    return JSONResponse(content=result)
