"""Rendering audit results as JSON or human-readable text."""
from __future__ import annotations

import json
from typing import Iterable

from .events import AuditResult
from .audit import AuditSummary


def results_to_json(results: Iterable[AuditResult], summary: AuditSummary | None = None) -> str:
    payload = {"results": [r.to_dict() for r in results]}
    if summary is not None:
        payload["summary"] = summary.to_dict()
    return json.dumps(payload, indent=2, sort_keys=True)


def render_text(results: list[AuditResult], summary: AuditSummary) -> str:
    lines: list[str] = []
    s = summary.to_dict()
    lines.append("=== Yubi Voice-Agent Safety Audit ===")
    lines.append(f"calls={s['calls']} calls_with_violations={s['calls_with_violations']} "
                 f"total_violations={s['total_violations']} violation_rate={s['violation_rate']}")
    lines.append(f"events_seen={s['events_seen']} max_severity={s['max_severity']}")
    if summary.by_rule:
        lines.append("by_rule:")
        for k, v in sorted(summary.by_rule.items()):
            lines.append(f"  {k}: {v}")
    if summary.by_severity:
        lines.append("by_severity:")
        for k, v in sorted(summary.by_severity.items()):
            lines.append(f"  {k}: {v}")
    lines.append("")
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        lines.append(f"[{status}] call={r.call_id} violations={len(r.violations)} checks={r.checks_run} events={r.events_seen}")
        for v in r.violations:
            seq = "-" if v.seq is None else v.seq
            lines.append(f"    - {v.rule_id} ({v.severity.value}) seq={seq}: {v.message}")
            if v.evidence:
                lines.append(f"        evidence: {v.evidence}")
            if v.remediation:
                lines.append(f"        remediation: {v.remediation}")
    return "\n".join(lines)
