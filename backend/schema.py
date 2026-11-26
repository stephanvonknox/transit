"""
Shared forensic data types and deterministic scoring for Veritas v2.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ANALYZER_VERSION = "3.0.0"

# ── Scoring thresholds ────────────────────────────────────────────────────────
# Raw score is a sum of weighted evidence contributions (0.0–1.0).
_AUTHENTIC_MAX = 0.29   # below this → authentic
_UNCERTAIN_MAX = 0.54   # between _AUTHENTIC_MAX and this → uncertain

# Single-tool cap: we never claim certainty from one detector alone.
_TAMPERED_CAP_SINGLE   = 88
# Ensemble cap: multiple independent signals agreeing warrants higher confidence.
# Still capped at 96 — "certainty" is never claimed in forensics.
_TAMPERED_CAP_ENSEMBLE = 96


def compute_verdict(raw_score: float, ensemble: bool = False) -> tuple[str, int]:
    """
    Map accumulated raw_score [0,1] → (verdict, confidence_pct).

    Thresholds are conservative by design: ambiguous signals land in
    'uncertain' rather than 'tampered'. Score is clamped to [0, 1]
    before conversion to avoid negative confidence from penalty terms.

    ensemble=True uses a higher cap (96 vs 88) because multiple
    independent detectors agreeing provides stronger evidence.
    """
    cap = _TAMPERED_CAP_ENSEMBLE if ensemble else _TAMPERED_CAP_SINGLE
    pct = round(min(max(raw_score, 0.0), 1.0) * 100)
    if pct <= round(_AUTHENTIC_MAX * 100):
        return "authentic", pct
    if pct <= round(_UNCERTAIN_MAX * 100):
        return "uncertain", pct
    return "tampered", min(pct, cap)


# ── Evidence ledger ───────────────────────────────────────────────────────────

@dataclass
class Evidence:
    """One unit of measurable forensic evidence backing a finding."""
    method: str                          # detector name / technique
    signal: str                          # what was measured
    normalized_score: float              # 0.0–1.0 contribution of this signal
    confidence_contribution: float       # same value, kept separate for clarity
    limitations: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "signal": self.signal,
            "normalized_score": round(self.normalized_score, 4),
            "confidence_contribution": round(self.confidence_contribution, 4),
            "limitations": self.limitations,
            "metadata": self.metadata,
        }


@dataclass
class Finding:
    """One documented forensic anomaly with full evidence provenance."""
    id: int
    severity: str                            # "high" | "medium" | "low"
    title: str
    description: str
    meta: list[str]
    evidence: list[Evidence] = field(default_factory=list)
    annotation: dict[str, float] | None = None   # {x, y, w, h} normalized 0-1

    def to_dict(self) -> dict:
        d: dict[str, Any] = {
            "id": self.id,
            "severity": self.severity,
            "title": self.title,
            "description": self.description,
            "meta": self.meta,
            "evidence": [e.to_dict() for e in self.evidence],
        }
        if self.annotation:
            d["annotation"] = self.annotation
        return d


# ── Common limitations ────────────────────────────────────────────────────────

ANALYZER_LIMITATIONS = [
    "Results are heuristic indicators, not legal or forensic proof.",
    "Analysis is limited to structural and metadata signals; content semantics are not verified.",
    "Metadata fields can be altered by routine software workflows without fraudulent intent.",
    "This tool does not substitute for expert forensic examination or chain-of-custody verification.",
]
