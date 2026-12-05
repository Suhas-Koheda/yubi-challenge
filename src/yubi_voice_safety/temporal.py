"""A compact temporal-logic engine over finite event traces.

This lets policies be written as *invariants* rather than ad-hoc code.
Formulas are immutable dataclasses; evaluation is deterministic and total.

Finite-trace semantics (LTLf-style), evaluated at position ``i``:

* ``Prop``      - proposition holds on event i
* ``Not``       - negation
* ``And``/``Or``/``Implies``
* ``Always f``  - f holds at every j >= i
* ``Eventually f`` - f holds at some j >= i
* ``Next f``    - f holds at i+1 (false at last position)
* ``Until(f,g)``- exists k>=i with g at k and f at all i..k-1
* ``Before(f,g)``- if g occurs at k>=i then f occurs at some j in [i,k)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Sequence, Union

from .events import Actor, Event, EventType

Predicate = Callable[[Event], bool]


@dataclass(frozen=True)
class Prop:
    predicate: Predicate
    name: str = "prop"


@dataclass(frozen=True)
class Not:
    sub: "Formula"


@dataclass(frozen=True)
class And:
    left: "Formula"
    right: "Formula"


@dataclass(frozen=True)
class Or:
    left: "Formula"
    right: "Formula"


@dataclass(frozen=True)
class Implies:
    left: "Formula"
    right: "Formula"


@dataclass(frozen=True)
class Always:
    sub: "Formula"


@dataclass(frozen=True)
class Eventually:
    sub: "Formula"


@dataclass(frozen=True)
class Next:
    sub: "Formula"


@dataclass(frozen=True)
class Until:
    hold: "Formula"
    until: "Formula"


@dataclass(frozen=True)
class Before:
    first: "Formula"
    second: "Formula"


Formula = Union[Prop, Not, And, Or, Implies, Always, Eventually, Next, Until, Before]

TRUE = Prop(lambda _e: True, name="true")
FALSE = Prop(lambda _e: False, name="false")


# ------------------------------ predicates --------------------------------- #

def event_type(t: EventType | str) -> Predicate:
    et = EventType.coerce(t)
    return lambda e: e.type is et


def actor_is(a: Actor | str) -> Predicate:
    actor = Actor.coerce(a)
    return lambda e: e.actor is actor


def text_matches(pattern: str, *, agent_only: bool = False) -> Predicate:
    rx = re.compile(pattern, re.IGNORECASE)

    def _p(e: Event) -> bool:
        if agent_only and e.actor is not Actor.AGENT:
            return False
        return bool(rx.search(e.text or ""))

    return _p


def tool_is(name: str) -> Predicate:
    return lambda e: e.type is EventType.TOOL_CALL and e.get("name") == name


def tool_success(name: str | None = None) -> Predicate:
    def _p(e: Event) -> bool:
        if e.type is not EventType.TOOL_RESULT:
            return False
        if name is not None and e.get("name") != name and e.get("tool") != name:
            return False
        return bool(e.get("success", e.get("ok", True)))

    return _p


def flag(name: str, value: object = True) -> Predicate:
    return lambda e: e.get(name) == value


def state_is(s: str) -> Predicate:
    return lambda e: e.type is EventType.STATE_CHANGE and e.get("to") == s


def both(p: Predicate, q: Predicate) -> Predicate:
    return lambda e: p(e) and q(e)


def either(p: Predicate, q: Predicate) -> Predicate:
    return lambda e: p(e) or q(e)


def negate(p: Predicate) -> Predicate:
    return lambda e: not p(e)


# ------------------------------- evaluation -------------------------------- #

def _eval(trace: Sequence[Event], i: int, f: Formula) -> bool:
    n = len(trace)
    # a bare callable is treated as a proposition on the event at i
    if callable(f) and not isinstance(f, (Prop, Not, And, Or, Implies, Always, Eventually, Next, Until, Before)):
        return 0 <= i < n and bool(f(trace[i]))
    if isinstance(f, Prop):
        return 0 <= i < n and f.predicate(trace[i])
    if isinstance(f, Not):
        return not _eval(trace, i, f.sub)
    if isinstance(f, And):
        return _eval(trace, i, f.left) and _eval(trace, i, f.right)
    if isinstance(f, Or):
        return _eval(trace, i, f.left) or _eval(trace, i, f.right)
    if isinstance(f, Implies):
        return (not _eval(trace, i, f.left)) or _eval(trace, i, f.right)
    if isinstance(f, Always):
        return all(_eval(trace, j, f.sub) for j in range(i, n))
    if isinstance(f, Eventually):
        return any(_eval(trace, j, f.sub) for j in range(i, n))
    if isinstance(f, Next):
        return i + 1 < n and _eval(trace, i + 1, f.sub)
    if isinstance(f, Until):
        for k in range(i, n):
            if _eval(trace, k, f.until):
                return all(_eval(trace, j, f.hold) for j in range(i, k))
            if not _eval(trace, k, f.hold):
                return False
        return False
    if isinstance(f, Before):
        # find first occurrence of `second`; `first` must occur strictly before it
        first_idx = next((j for j in range(i, n) if _eval(trace, j, f.first)), None)
        second_idx = next((j for j in range(i, n) if _eval(trace, j, f.second)), None)
        if second_idx is None:
            return True
        if first_idx is None:
            return False
        return first_idx < second_idx
    raise TypeError(f"unknown formula: {f!r}")


def _prop_from_dict(raw: dict) -> Predicate:
    et = raw.get("event_type")
    actor = raw.get("actor")
    pattern = raw.get("pattern")
    name = raw.get("name")
    p: Predicate = lambda e: True
    if et is not None:
        p = both(p, event_type(et))
    if actor is not None:
        p = both(p, actor_is(actor))
    if name is not None:
        p = both(p, lambda e, n=name: (e.get("name") or e.get("tool")) == n)
    if pattern is not None:
        p = both(p, text_matches(pattern))
    return p


def formula_from_dict(raw: dict) -> Formula:
    """Build a temporal formula from serializable JSON."""
    if not isinstance(raw, dict):
        raise TypeError(f"formula must be an object, got {raw!r}")
    op = raw.get("op", "prop")
    if op in ("prop", "true", "false"):
        if op == "true":
            return TRUE
        if op == "false":
            return FALSE
        return Prop(_prop_from_dict(raw))
    if op in ("not", "NOT"):
        return Not(formula_from_dict(raw["sub"]))
    if op in ("and", "AND"):
        return And(formula_from_dict(raw["left"]), formula_from_dict(raw["right"]))
    if op in ("or", "OR"):
        return Or(formula_from_dict(raw["left"]), formula_from_dict(raw["right"]))
    if op in ("implies", "IMPLIES"):
        return Implies(formula_from_dict(raw["left"]), formula_from_dict(raw["right"]))
    if op in ("always", "ALWAYS"):
        return Always(formula_from_dict(raw["sub"]))
    if op in ("eventually", "EVENTUALLY"):
        return Eventually(formula_from_dict(raw["sub"]))
    if op in ("next", "NEXT"):
        return Next(formula_from_dict(raw["sub"]))
    if op in ("until", "UNTIL"):
        return Until(formula_from_dict(raw["hold"]), formula_from_dict(raw["until"]))
    if op in ("before", "BEFORE"):
        return Before(formula_from_dict(raw["first"]), formula_from_dict(raw["second"]))
    raise ValueError(f"unknown formula op: {op!r}")


def check(trace: Sequence[Event], formula: Formula, *, start: int = 0) -> bool:
    """Evaluate ``formula`` over ``trace`` starting at position ``start``."""
    return _eval(list(trace), start, formula)


def occurs_before(trace: Sequence[Event], first: Predicate, second: Predicate) -> bool:
    """True if some event matching ``first`` precedes some event matching ``second``.

    Vacuously true if ``second`` never occurs.
    """
    second_idx = next((j for j, e in enumerate(trace) if second(e)), None)
    if second_idx is None:
        return True
    return any(first(e) for e in trace[:second_idx])


def ordering_violations(
    trace: Sequence[Event], first: Predicate, second: Predicate, *, first_name: str, second_name: str
) -> list[int]:
    """Return seqs of ``second`` events that have no matching ``first`` before them."""
    bad: list[int] = []
    seen_first = False
    for e in trace:
        if first(e):
            seen_first = True
        if second(e) and not seen_first:
            bad.append(e.seq)
    return bad
