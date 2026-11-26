"""
Shared base types for the parallel forensic worker ensemble.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Region:
    """Normalized spatial region [0,1] flagged by a worker."""
    x: float
    y: float
    w: float
    h: float
    score: float  # per-region confidence 0-1

    def to_dict(self) -> dict:
        return {
            "x": round(self.x, 4), "y": round(self.y, 4),
            "w": round(self.w, 4), "h": round(self.h, 4),
            "score": round(self.score, 4),
        }


@dataclass
class WorkerResult:
    """Output from one forensic worker."""
    name: str          # short identifier e.g. "ela", "noise"
    label: str         # human label e.g. "Error Level Analysis"
    score: float       # manipulation probability 0.0–1.0
    weight: float      # base fusion weight (may be adjusted dynamically)
    regions: list[Region]
    findings: list[dict]   # pre-serialised Finding dicts
    status: str        # "ok" | "error" | "skipped" | "timeout"
    elapsed: float = 0.0
    metadata: dict = field(default_factory=dict)

    def is_valid(self) -> bool:
        return self.status == "ok"
