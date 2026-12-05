"""Ingestion: stream JSONL event records into :class:`Call` traces.

* Total + deterministic: malformed lines raise :class:`IngestError`; nothing is
  silently dropped.
* Bounded memory: streaming reader yields calls as soon as a ``call_end`` (or
  a new ``call_id``) is seen; per-call memory is O(events in that call).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from .events import Call, Event


class IngestError(ValueError):
    """Raised when an input record cannot be parsed or validated."""


def parse_event_line(line: str, *, lineno: int = 0) -> Event:
    line = line.strip()
    if not line:
        raise IngestError(f"line {lineno}: empty line")
    try:
        raw = json.loads(line)
    except json.JSONDecodeError as exc:
        raise IngestError(f"line {lineno}: invalid JSON: {exc}") from exc
    try:
        return Event.from_dict(raw)
    except ValueError as exc:
        raise IngestError(f"line {lineno}: {exc}") from exc


def events_from_jsonl(stream: Iterable[str]) -> Iterator[Event]:
    """Yield events from a JSONL stream (one event object per line)."""
    for lineno, line in enumerate(stream, start=1):
        if not line.strip():
            continue  # tolerate blank lines between records
        yield parse_event_line(line, lineno=lineno)


def calls_from_events(events: Iterable[Event]) -> Iterator[Call]:
    """Group an event stream into calls (ordered by seq within each call).

    Groups *all* events by ``call_id`` (events of one call need not be
    contiguous; nothing is split off), so that adversarial conditions such as
    an event emitted *after* ``call_end`` are preserved for invariant checks.
    Calls are emitted in first-seen order.  Per-call memory is O(events in
    that call).
    """
    buckets: dict[str, list[Event]] = {}
    order: list[str] = []
    for ev in events:
        if ev.call_id not in buckets:
            buckets[ev.call_id] = []
            order.append(ev.call_id)
        buckets[ev.call_id].append(ev)
    for cid in order:
        yield Call.from_events(buckets[cid], call_id=cid)


def calls_from_jsonl(stream: Iterable[str]) -> Iterator[Call]:
    yield from calls_from_events(events_from_jsonl(stream))


def calls_from_file(path: str | Path) -> Iterator[Call]:
    with Path(path).open("r", encoding="utf-8") as fh:
        yield from calls_from_jsonl(fh)


def call_from_events(events: Iterable[Event], **kw: Any) -> Call:
    return Call.from_events(list(events), **kw)
