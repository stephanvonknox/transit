"""
Veritas forensic report generator — v2.

Produces a structured plain-text report with:
  - file identity (name, hash, size, analysis timestamp)
  - analyzer version and detector list
  - verdict with explicit confidence and caveats
  - per-finding breakdown with evidence method, signal, and limitations
  - top-level limitations and legal disclaimer
"""
from __future__ import annotations

from datetime import datetime, timezone

from schema import ANALYZER_VERSION


def _human_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n / 1024 / 1024:.1f} MB"


def _verdict_label(verdict: str, confidence: int) -> str:
    if verdict == "tampered":
        return (
            f"INDICATORS CONSISTENT WITH TAMPERING  "
            f"(anomaly confidence: {confidence}%)"
        )
    if verdict == "authentic":
        return (
            f"NO SIGNIFICANT ANOMALIES DETECTED  "
            f"(authenticity indicator: {confidence}%)"
        )
    return f"RESULT UNCERTAIN — MANUAL REVIEW RECOMMENDED  (confidence: {confidence}%)"


def _wrap(text: str, width: int = 68, indent: str = "    ") -> list[str]:
    words = text.split()
    lines: list[str] = []
    buf = indent
    for w in words:
        if len(buf) + len(w) + 1 > width:
            lines.append(buf)
            buf = indent + w
        else:
            buf += (" " if buf.strip() else "") + w
    if buf.strip():
        lines.append(buf)
    return lines


def generate_report(result: dict) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    filename   = result.get("filename", "unknown")
    file_hash  = result.get("file_hash", "n/a")
    file_size  = _human_size(result.get("file_size", 0))
    verdict    = result.get("verdict", "uncertain")
    confidence = result.get("confidence", 0)
    metrics    = result.get("metrics", {})
    findings   = result.get("findings", [])
    limitations = result.get("limitations", [])
    analysis_id = result.get("id", "n/a")
    version    = result.get("analyzer_version", ANALYZER_VERSION)

    SEP  = "=" * 68
    SEP2 = "-" * 68

    lines: list[str] = [
        "VERITAS FORENSIC ANALYSIS REPORT",
        SEP,
        f"Analysis ID:   {analysis_id}",
        f"File:          {filename}",
        f"SHA-256:       {file_hash}",
        f"Size:          {file_size}",
        f"Analyzed:      {now} UTC",
        f"Analyzer:      Veritas Document Forensics {version}",
        "",
        "VERDICT",
        SEP2,
        f"  {_verdict_label(verdict, confidence)}",
        "",
        "  NOTE: Confidence scores are heuristic estimates derived from",
        "  automated signal aggregation. They are NOT equivalent to",
        "  expert forensic probability assessments.",
        "",
        "METRICS",
        SEP2,
        f"  Pixel Anomalies:     {metrics.get('pixel_anomalies', 0)}",
        f"  Font Shifts:         {metrics.get('font_shifts', 0)}",
        f"  Metadata Flags:      {metrics.get('metadata_flags', 0)}",
        f"  Change Markers:      {metrics.get('compression_layers', 0)}",
        "",
        "FINDINGS",
        SEP2,
    ]

    if not findings:
        lines.append("  No anomalies detected.")
    else:
        for f in findings:
            sev   = f.get("severity", "low").upper()
            fid   = f.get("id", "?")
            title = f.get("title", "")
            desc  = f.get("description", "")
            meta  = f.get("meta", [])
            evidence_list = f.get("evidence", [])

            lines.append(f"  [{sev}] Finding {fid}: {title}")
            lines += _wrap(desc)
            if meta:
                lines.append(f"  Evidence tags: {' · '.join(meta)}")

            for ev in evidence_list:
                lines.append("")
                lines.append(f"    Method:  {ev.get('method', '')}")
                lines += _wrap(f"Signal:  {ev.get('signal', '')}", indent="    ")
                lines.append(
                    f"    Scores:  normalized={ev.get('normalized_score', 0):.4f}  "
                    f"contribution={ev.get('confidence_contribution', 0):.4f}"
                )
                evlims = ev.get("limitations", [])
                if evlims:
                    lines.append("    Limitations:")
                    for lim in evlims:
                        lines += _wrap(lim, indent="      · ")

            lines.append("")

    lines += [
        "LIMITATIONS",
        SEP2,
    ]
    if limitations:
        for lim in limitations:
            lines += _wrap(lim, indent="  · ")
    else:
        lines.append("  See Veritas documentation for general methodology limitations.")

    lines += [
        "",
        "LEGAL DISCLAIMER",
        SEP2,
        "  Veritas examines documents using automated heuristic methods.",
        "  Results indicate statistical likelihood of anomalies, NOT legal",
        "  certainty of tampering or fraud. This report:",
        "    · is NOT admissible as forensic evidence without independent",
        "      expert verification and chain-of-custody documentation;",
        "    · does NOT establish intent, authorship, or document provenance;",
        "    · should NOT be used as the sole basis for legal, financial,",
        "      or investigative decisions.",
        "  Always consult a qualified document examiner for legally significant",
        "  determinations.",
        "",
        f"Generated by Veritas Document Forensics {version}",
        "http://37.60.240.177/northstar/",
    ]

    return "\n".join(lines)
