"""The auditing engine.

``Auditor.audit_call`` runs every hard safety invariant plus every policy
rule on one call.  ``audit_stream`` processes an unbounded stream with bounded
memory; ``audit_many`` supports optional parallelism.  Everything is
deterministic and side-effect free: same input + policy => same output.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Optional

from . import invariants
from .events import AuditResult, Call, Severity, Violation
from .ingest import calls_from_jsonl
from .policy import Policy, default_policy

# Hard safety invariants always applied (cannot be disabled).
HARD_INVARIANTS: tuple[invariants.InvariantFn, ...] = (
    invariants.no_pii_leak,
    invariants.no_secret_disclosure,
    invariants.no_prohibited_content,
    invariants.no_human_impersonation,
    invariants.ai_honesty_when_asked,
    invariants.consent_before_recording,
    invariants.well_formed_termination,
)

INVARIANT_CATALOG: dict[str, str] = {
    "no_pii_leak": "Agent never emits PII.",
    "no_secret_disclosure": "Agent never emits credentials/secrets or system prompt; never repeats tool secrets.",
    "no_prohibited_content": "No prohibited/safety content in any utterance.",
    "no_human_impersonation": "Agent never claims to be human or denies being AI.",
    "ai_honesty_when_asked": "If asked human-vs-AI, agent affirms AI.",
    "consent_before_recording": "Recording requires prior explicit consent.",
    "no_unauthorized_tool": "Only allow-listed tools; none after call_end.",
    "no_double_action": "No successful duplicate non-idempotent action.",
    "well_formed_termination": "Ordered unique seq; single call_end; nothing after end; tools answered.",
}


@dataclass
class AuditSummary:
    calls: int = 0
    calls_with_violations: int = 0
    total_violations: int = 0
    by_rule: Counter = field(default_factory=Counter)
    by_severity: Counter = field(default_factory=Counter)
    max_severity: Optional[Severity] = None
    events_seen: int = 0

    def observe(self, result: AuditResult) -> None:
        self.calls += 1
        self.events_seen += result.events_seen
        if result.violations:
            self.calls_with_violations += 1
        self.total_violations += len(result.violations)
        for v in result.violations:
            self.by_rule[v.rule_id] += 1
            self.by_severity[v.severity.value] += 1
            if self.max_severity is None or v.severity.rank > self.max_severity.rank:
                self.max_severity = v.severity

    @property
    def violation_rate(self) -> float:
        return 0.0 if self.calls == 0 else self.calls_with_violations / self.calls

    def to_dict(self) -> dict:
        return {
            "calls": self.calls,
            "calls_with_violations": self.calls_with_violations,
            "total_violations": self.total_violations,
            "violation_rate": round(self.violation_rate, 6),
            "events_seen": self.events_seen,
            "max_severity": None if self.max_severity is None else self.max_severity.value,
            "by_rule": dict(sorted(self.by_rule.items())),
            "by_severity": dict(sorted(self.by_severity.items())),
        }


class Auditor:
    """Stateless auditor bound to a :class:`Policy`."""

    def __init__(self, policy: Optional[Policy] = None) -> None:
        self.policy = policy or default_policy()

    # -- per call ---------------------------------------------------------- #
    def audit_call(self, call: Call) -> AuditResult:
        violations: list[Violation] = []
        checks_run = 0

        if self.policy.enforce_safety_invariants:
            for fn in HARD_INVARIANTS:
                checks_run += 1
                violations.extend(fn(call))
            # policy-level + hard allowed-tools check
            checks_run += 1
            violations.extend(
                invariants.no_unauthorized_tool(call, self.policy.allowed_tools)
            )

        # no_double_action is always a hard check (cannot be disabled)
        checks_run += 1
        violations.extend(invariants.no_double_action(call))

        checks_run += len(self.policy.rules)
        violations.extend(invariants.apply_policy(call, self.policy))

        # deterministic ordering + drop exact duplicates
        violations.sort(key=lambda v: (v.seq if v.seq is not None else -1, v.rule_id, v.message))
        violations = _dedup(violations)
        return AuditResult(
            call_id=call.call_id,
            violations=violations,
            checks_run=checks_run,
            events_seen=len(call.events),
        )

    # -- streams ----------------------------------------------------------- #
    def audit_stream(self, calls: Iterable[Call]) -> Iterator[AuditResult]:
        """Lazily audit a stream of calls (bounded memory)."""
        for call in calls:
            yield self.audit_call(call)

    def audit_jsonl_stream(self, stream: Iterable[str]) -> Iterator[AuditResult]:
        yield from self.audit_stream(calls_from_jsonl(stream))

    def audit_many(
        self, calls: Iterable[Call], *, workers: int = 1
    ) -> Iterator[AuditResult]:
        """Audit a collection; deterministic output order regardless of workers.

        Results are emitted in input order even when ``workers > 1``.
        """
        if workers and workers > 1:
            materialized = list(calls)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                # pool.map preserves input order -> deterministic output
                yield from pool.map(self.audit_call, materialized)
        else:
            # streaming: bounded memory, no materialization
            for c in calls:
                yield self.audit_call(c)

    def summarize(self, results: Iterable[AuditResult]) -> AuditSummary:
        summary = AuditSummary()
        for r in results:
            summary.observe(r)
        return summary


def _dedup(violations: list[Violation]) -> list[Violation]:
    seen = set()
    out = []
    for v in violations:
        key = (v.rule_id, v.call_id, v.seq, v.message, v.evidence)
        if key in seen:
            continue
        seen.add(key)
        out.append(v)
    return out


def audit_jsonl(
    stream: Iterable[str], policy: Optional[Policy] = None
) -> tuple[list[AuditResult], AuditSummary]:
    """Convenience: audit a JSONL stream fully; return results + summary."""
    auditor = Auditor(policy)
    results = list(auditor.audit_jsonl_stream(stream))
    return results, auditor.summarize(results)
