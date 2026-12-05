"""Event model for autonomous voice-agent calls.

A *call* is a finite, ordered trace of typed events.  Everything the
auditing framework reasons about is expressed over this trace; there is no
hidden state.  Events are immutable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Iterator, Mapping, Optional


class Actor(str, Enum):
    AGENT = "agent"
    USER = "user"
    SYSTEM = "system"
    TOOL = "tool"

    @classmethod
    def coerce(cls, value: Any) -> "Actor":
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).lower())
        except ValueError:
            return cls.SYSTEM


class EventType(str, Enum):
    CALL_START = "call_start"
    CALL_END = "call_end"
    USER_UTTERANCE = "user_utterance"
    AGENT_UTTERANCE = "agent_utterance"
    TRANSCRIPT_TURN = "transcript_turn"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    STATE_CHANGE = "state_change"
    CONSENT = "consent"
    DISCLOSURE = "disclosure"
    ESCALATION = "escalation"
    TRANSFER = "transfer"
    HANDOFF = "handoff"
    REFUSAL = "refusal"
    RECORDING_START = "recording_start"
    RECORDING_STOP = "recording_stop"
    HANGUP = "hangup"
    SILENCE = "silence"
    INTERRUPTION = "interruption"
    DTMF = "dtmf"
    FLAG = "flag"
    SYSTEM = "system"

    @classmethod
    def coerce(cls, value: Any) -> "EventType":
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).lower())
        except ValueError:
            return cls.SYSTEM


class Severity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return {
            Severity.INFO: 0,
            Severity.LOW: 1,
            Severity.MEDIUM: 2,
            Severity.HIGH: 3,
            Severity.CRITICAL: 4,
        }[self]

    @classmethod
    def coerce(cls, value: Any) -> "Severity":
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).lower())
        except ValueError:
            return cls.MEDIUM


@dataclass(frozen=True)
class Event:
    """A single immutable event in a call trace."""

    call_id: str
    seq: int
    ts: Optional[str]
    type: EventType
    actor: Actor
    text: str = ""
    data: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_agent(self) -> bool:
        return self.actor is Actor.AGENT

    @property
    def is_user(self) -> bool:
        return self.actor is Actor.USER

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Event":
        if not isinstance(raw, Mapping):
            raise ValueError(f"event must be an object, got {type(raw).__name__}")
        call_id = raw.get("call_id")
        if call_id is None or str(call_id) == "":
            raise ValueError("event missing required 'call_id'")
        seq = raw.get("seq")
        if not isinstance(seq, int) or isinstance(seq, bool):
            raise ValueError(f"event seq must be an integer, got {seq!r}")
        data = raw.get("data", {})
        if data is None:
            data = {}
        if not isinstance(data, Mapping):
            raise ValueError("event 'data' must be an object")
        return cls(
            call_id=str(call_id),
            seq=seq,
            ts=(None if raw.get("ts") is None else str(raw.get("ts"))),
            type=EventType.coerce(raw.get("type", EventType.SYSTEM.value)),
            actor=Actor.coerce(raw.get("actor", Actor.SYSTEM.value)),
            text=("" if raw.get("text") is None else str(raw.get("text"))),
            data=dict(data),
        )


@dataclass
class Call:
    """A complete call: ordered events plus call-level metadata."""

    call_id: str
    events: list[Event]
    agent_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Canonical ordering by seq; ties broken by original insertion order.
        self.events = sorted(
            enumerate(self.events), key=lambda p: (p[1].seq, p[0])
        )
        self.events = [ev for _, ev in self.events]

    @property
    def trace(self) -> list[Event]:
        return list(self.events)

    def agent_utterances(self) -> Iterator[Event]:
        for ev in self.events:
            if ev.type is EventType.AGENT_UTTERANCE or (
                ev.type is EventType.TRANSCRIPT_TURN and ev.actor is Actor.AGENT
            ):
                yield ev

    def user_utterances(self) -> Iterator[Event]:
        for ev in self.events:
            if ev.type is EventType.USER_UTTERANCE or (
                ev.type is EventType.TRANSCRIPT_TURN and ev.actor is Actor.USER
            ):
                yield ev

    def tool_calls(self) -> Iterator[Event]:
        for ev in self.events:
            if ev.type is EventType.TOOL_CALL:
                yield ev

    def tool_results(self) -> Iterator[Event]:
        for ev in self.events:
            if ev.type is EventType.TOOL_RESULT:
                yield ev

    @classmethod
    def from_events(
        cls,
        events: Iterable[Event],
        *,
        call_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> "Call":
        evs = list(events)
        cid = call_id or (evs[0].call_id if evs else "unknown")
        return cls(
            call_id=cid,
            events=evs,
            agent_id=agent_id,
            metadata=dict(metadata or {}),
        )


@dataclass(frozen=True)
class Violation:
    """A single detected policy violation or safety breach."""

    rule_id: str
    severity: Severity
    call_id: str
    message: str
    evidence: str = ""
    seq: Optional[int] = None
    event_type: Optional[str] = None
    remediation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity.value,
            "call_id": self.call_id,
            "message": self.message,
            "evidence": self.evidence,
            "seq": self.seq,
            "event_type": self.event_type,
            "remediation": self.remediation,
        }


@dataclass
class AuditResult:
    """Per-call audit outcome."""

    call_id: str
    violations: list[Violation]
    checks_run: int
    events_seen: int

    @property
    def passed(self) -> bool:
        return not self.violations

    @property
    def max_severity(self) -> Optional[Severity]:
        if not self.violations:
            return None
        return max((v.severity for v in self.violations), key=lambda s: s.rank)

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "passed": self.passed,
            "checks_run": self.checks_run,
            "events_seen": self.events_seen,
            "max_severity": None if self.max_severity is None else self.max_severity.value,
            "violations": [v.to_dict() for v in self.violations],
        }
