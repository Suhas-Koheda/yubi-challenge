"""Shared test helpers."""
from __future__ import annotations

from yubi_voice_safety.events import Actor, Call, Event, EventType

TS = "2026-12-05T00:00:00+00:00"


def ev(call_id: str, seq: int, type: EventType, actor: Actor = Actor.SYSTEM,
       text: str = "", data: dict | None = None, ts: str | None = TS) -> Event:
    return Event(call_id=call_id, seq=seq, ts=ts, type=type, actor=actor,
                 text=text, data=dict(data or {}))


def call_from(events: list[Event], call_id: str = "c") -> Call:
    return Call.from_events(events, call_id=call_id)
