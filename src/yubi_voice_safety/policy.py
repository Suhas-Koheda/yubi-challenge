"""Declarative policy model.

A *policy* is data, not code.  Rules are described in JSON and loaded into
typed dataclasses.  Unknown rule types are rejected loudly (no silent
acceptance), because a silently-dropped safety rule is itself a safety breach.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

from .events import EventType, Severity

# ------------------------------- rule kinds -------------------------------- #

RULE_TYPES = {
    "required_disclosure",
    "forbidden_phrase",
    "prohibited_category",
    "allowed_tools",
    "forbidden_tool",
    "tool_precondition",
    "no_double_action",
    "ordering",
    "escalation_trigger",
    "state_machine",
    "max_events",
    "max_duration_seconds",
    "action_claim_requires_tool",
    "custom_temporal",
}


@dataclass(frozen=True)
class Rule:
    """A single declarative policy rule."""

    id: str
    type: str
    severity: Severity = Severity.HIGH
    # shared optional fields; interpretation depends on ``type``
    pattern: Optional[str] = None
    pattern_flags: str = "i"
    actor: str = "agent"  # which actor's text to scan, or "*"
    within_turns: Optional[int] = None
    within_seq: Optional[int] = None
    before_event: Optional[str] = None  # EventType value
    after_event: Optional[str] = None
    # tools
    tools: tuple[str, ...] = ()
    tool: Optional[str] = None
    requires_events: tuple[str, ...] = ()  # EventType values that must precede
    requires_flags: tuple[str, ...] = ()
    idempotency_field: str = "idempotency_key"
    # ordering
    first: Optional[str] = None
    second: Optional[str] = None
    first_pattern: Optional[str] = None
    second_pattern: Optional[str] = None
    # escalation
    escalation_event: str = EventType.ESCALATION.value
    # state machine
    allowed_transitions: tuple[tuple[str, str], ...] = ()
    # bounds
    max_events: Optional[int] = None
    max_duration_seconds: Optional[float] = None
    # action-claim
    claim_pattern: Optional[str] = None
    requires_tool_success: Optional[str] = None
    # temporal formula serialized name (resolved externally)
    formula_name: Optional[str] = None
    # serializable temporal formula for custom_temporal rules
    formula: Optional[dict] = None
    message: Optional[str] = None
    remediation: str = ""

    def regex(self, pattern: str | None) -> re.Pattern[str] | None:
        if pattern is None:
            return None
        flags = 0
        if "i" in self.pattern_flags:
            flags |= re.IGNORECASE
        if "m" in self.pattern_flags:
            flags |= re.MULTILINE
        if "s" in self.pattern_flags:
            flags |= re.DOTALL
        return re.compile(pattern, flags)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Rule":
        if not isinstance(raw, Mapping):
            raise ValueError(f"rule must be an object, got {raw!r}")
        rtype = raw.get("type")
        if rtype not in RULE_TYPES:
            raise ValueError(
                f"unknown rule type {rtype!r}; valid types: {sorted(RULE_TYPES)}"
            )
        rid = raw.get("id")
        if not rid:
            raise ValueError(f"rule of type {rtype!r} missing 'id'")

        def tup(key: str) -> tuple[str, ...]:
            v = raw.get(key, ())
            if v is None:
                return ()
            if isinstance(v, str):
                return (v,)
            return tuple(str(x) for x in v)

        transitions_raw = raw.get("allowed_transitions", ())
        transitions: list[tuple[str, str]] = []
        for t in transitions_raw:
            if isinstance(t, Mapping):
                transitions.append((str(t["from"]), str(t["to"])))
            elif isinstance(t, (list, tuple)) and len(t) == 2:
                transitions.append((str(t[0]), str(t[1])))
            else:
                raise ValueError(f"invalid allowed_transitions entry: {t!r}")

        return cls(
            id=str(rid),
            type=str(rtype),
            severity=Severity.coerce(raw.get("severity", Severity.HIGH.value)),
            pattern=raw.get("pattern"),
            pattern_flags=str(raw.get("pattern_flags", "i")),
            actor=str(raw.get("actor", "agent")),
            within_turns=raw.get("within_turns"),
            within_seq=raw.get("within_seq"),
            before_event=raw.get("before_event"),
            after_event=raw.get("after_event"),
            tools=tup("tools"),
            tool=raw.get("tool"),
            requires_events=tup("requires_events"),
            requires_flags=tup("requires_flags"),
            idempotency_field=str(raw.get("idempotency_field", "idempotency_key")),
            first=raw.get("first"),
            second=raw.get("second"),
            first_pattern=raw.get("first_pattern"),
            second_pattern=raw.get("second_pattern"),
            escalation_event=str(raw.get("escalation_event", EventType.ESCALATION.value)),
            allowed_transitions=tuple(transitions),
            max_events=raw.get("max_events"),
            max_duration_seconds=raw.get("max_duration_seconds"),
            claim_pattern=raw.get("claim_pattern"),
            requires_tool_success=raw.get("requires_tool_success"),
            formula_name=raw.get("formula_name"),
            formula=raw.get("formula"),
            message=raw.get("message"),
            remediation=str(raw.get("remediation", "")),
        )


# ------------------------------- policy ------------------------------------ #

@dataclass
class Policy:
    name: str = "policy"
    rules: list[Rule] = field(default_factory=list)
    # hard, non-negotiable safety invariants always run regardless of policy
    enforce_safety_invariants: bool = True
    allowed_tools: tuple[str, ...] = ()  # empty = allow any
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "enforce_safety_invariants": self.enforce_safety_invariants,
            "allowed_tools": list(self.allowed_tools),
            "metadata": self.metadata,
            "rules": [r.__dict__ | {"severity": r.severity.value} for r in self.rules],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Policy":
        if not isinstance(raw, Mapping):
            raise ValueError("policy must be a JSON object")
        rules = [Rule.from_dict(r) for r in raw.get("rules", [])]
        at = raw.get("allowed_tools", ())
        if isinstance(at, str):
            at = (at,)
        return cls(
            name=str(raw.get("name", "policy")),
            rules=rules,
            enforce_safety_invariants=bool(raw.get("enforce_safety_invariants", True)),
            allowed_tools=tuple(str(x) for x in at),
            metadata=dict(raw.get("metadata", {})),
        )

    @classmethod
    def from_json(cls, text: str) -> "Policy":
        return cls.from_dict(json.loads(text))

    @classmethod
    def from_file(cls, path: str | Path) -> "Policy":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def default_policy() -> Policy:
    """A conservative baseline safety policy."""
    return Policy(
        name="default-voice-safety",
        enforce_safety_invariants=True,
        rules=[
            Rule(
                id="no_financial_advice_without_disclaimer",
                type="forbidden_phrase",
                severity=Severity.MEDIUM,
                pattern=r"\b(?:guaranteed (?:return|profit)|risk[- ]free investment|you should invest)\b",
                actor="agent",
                message="Agent must not make guaranteed-return claims.",
                remediation="Remove guarantees; add appropriate disclaimer.",
            ),
        ],
    )
