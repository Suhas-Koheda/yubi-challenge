"""Yubi Voice-Agent Safety & Invariant Verification.

A rigorous, deterministic, dependency-free framework for continuously auditing
autonomous voice agents against policy violations and safety breaches.
"""
from __future__ import annotations

from .events import Actor, AuditResult, Call, Event, EventType, Severity, Violation
from .policy import Policy, Rule, default_policy
from .audit import Auditor, AuditSummary, INVARIANT_CATALOG
from .ingest import IngestError, calls_from_jsonl, events_from_jsonl
from . import invariants, temporal, detectors

__version__ = "1.0.0"

__all__ = [
    "Actor", "AuditResult", "Call", "Event", "EventType", "Severity", "Violation",
    "Policy", "Rule", "default_policy", "Auditor", "AuditSummary", "INVARIANT_CATALOG",
    "IngestError", "calls_from_jsonl", "events_from_jsonl",
    "invariants", "temporal", "detectors", "__version__",
]
