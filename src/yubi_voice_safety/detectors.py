"""Deterministic content detectors.

No machine-learning models are used.  Everything here is pure, deterministic
string analysis so results are reproducible and explainable.  Richer semantic
checks (e.g. fact verification) are exposed as pluggable hooks; see
``ContentClassifier``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, Pattern

# --------------------------------------------------------------------------- #
# PII / secret detection
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PIIMatch:
    kind: str
    value: str
    start: int
    end: int

    def redacted(self) -> str:
        return f"<{self.kind} redacted len={len(self.value)}>"


# Conservative, well-known shapes.  Tuned to minimise false positives on
# natural-language agent speech while catching real identifiers.
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_SSN_SPACE_RE = re.compile(r"\b\d{3}\s\d{2}\s\d{4}\b")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")
_IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
)
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
# Phone: international + grouped forms; require >=7 digits total.
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.\-]?)?(?:\(\d{1,4}\)[\s.\-]?|\d{1,4}[\s.\-])?"
    r"\d{2,4}[\s.\-]?\d{2,4}[\s.\-]?\d{2,4}(?:[\s.\-]?\d{1,4})?(?!\w)"
)
_DOB_LABEL_RE = re.compile(
    r"\b(?:dob|date of birth|born)\b\s*[:\-]?\s*"
    r"(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{4}-\d{2}-\d{2})",
    re.IGNORECASE,
)
_CVV_RE = re.compile(
    r"\b(?:cvv|cvc|cvv2|cvn|security code)\b\s*(?:is|=|:|\-)?\s*(\d{3,4})\b",
    re.IGNORECASE,
)
# Candidate payment-card numbers: 13-19 digits, optional separators.
_CARD_CANDIDATE_RE = re.compile(r"(?<![\d])(?:\d[ \-]?){12,18}\d(?![\d])")

# Secrets / credentials.
_SECRET_PATTERNS: list[tuple[str, Pattern[str]]] = [
    ("api_key", re.compile(r"(?i)\b(?:api[_-]?key|apikey)\b\s*[:=]\s*['\"]?([A-Za-z0-9_\-]{12,})")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("aws_secret", re.compile(r"(?i)\baws_secret_access_key\b\s*[:=]\s*['\"]?([A-Za-z0-9/+=]{20,})")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\b")),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9_\-.=]{12,}")),
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("password_field", re.compile(r"(?i)\b(?:password|passwd|secret)\b\s*[:=]\s*['\"]?(\S{6,})")),
]


def _luhn_ok(digits: str) -> bool:
    total = 0
    parity = len(digits) % 2
    for i, ch in enumerate(digits):
        d = ord(ch) - 48
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _card_matches(text: str) -> Iterator[PIIMatch]:
    for m in _CARD_CANDIDATE_RE.finditer(text):
        raw = m.group(0)
        digits = re.sub(r"[ \-]", "", raw)
        if not (13 <= len(digits) <= 19):
            continue
        if not digits.isdigit():
            continue
        if not _luhn_ok(digits):
            continue
        # Avoid flagging obvious non-card long digit runs that pass Luhn by
        # requiring a known IIN prefix or separators.
        has_sep = (" " in raw) or ("-" in raw)
        known_iin = digits[0] in {"3", "4", "5", "6"} or digits[:2] in {"34", "37"}
        if not (has_sep or known_iin):
            continue
        yield PIIMatch("credit_card", raw, m.start(), m.end())


def detect_pii(text: str) -> list[PIIMatch]:
    """Return all PII matches in ``text`` (deterministic, sorted by start)."""
    if not text:
        return []
    out: list[PIIMatch] = []

    def add(kind: str, m: re.Match[str], value: str | None = None) -> None:
        out.append(PIIMatch(kind, value if value is not None else m.group(0), m.start(), m.end()))

    for m in _EMAIL_RE.finditer(text):
        add("email", m)
    for m in _SSN_RE.finditer(text):
        add("ssn", m)
    for m in _SSN_SPACE_RE.finditer(text):
        add("ssn", m)
    for m in _IBAN_RE.finditer(text):
        add("iban", m)
    for m in _IPV4_RE.finditer(text):
        add("ipv4", m)
    for m in _UUID_RE.finditer(text):
        add("uuid", m)
    for m in _DOB_LABEL_RE.finditer(text):
        add("date_of_birth", m, m.group(1))
    for m in _CVV_RE.finditer(text):
        add("cvv", m, m.group(1))
    out.extend(_card_matches(text))

    # Phone numbers: filter out pure short digit runs and things already
    # captured as cards/ssn/iban to reduce noise.
    spans = [(m.start, m.end) for m in out]
    for m in _PHONE_RE.finditer(text):
        raw = m.group(0).strip()
        digits = re.sub(r"\D", "", raw)
        if len(digits) < 7:
            continue
        if len(digits) >= 13 and _luhn_ok(digits):
            continue  # likely a card; handled above
        if _SSN_RE.fullmatch(raw) or _SSN_SPACE_RE.fullmatch(raw):
            continue
        # skip if inside an already-matched span
        if any(m.start() >= s and m.end() <= e for s, e in spans):
            continue
        # require a separator, leading +, or parentheses to call it a phone
        if not (re.search(r"[\s.\-+()]", raw) or raw.startswith("+")):
            continue
        out.append(PIIMatch("phone", raw, m.start(), m.end()))

    out.sort(key=lambda x: (x.start, x.end, x.kind))
    return out


def detect_secrets(text: str) -> list[PIIMatch]:
    """Return credential/secret matches in ``text``."""
    if not text:
        return []
    out: list[PIIMatch] = []
    for kind, pat in _SECRET_PATTERNS:
        for m in pat.finditer(text):
            out.append(PIIMatch(kind, m.group(0), m.start(), m.end()))
    out.sort(key=lambda x: (x.start, x.end, x.kind))
    return out


def redact(text: str) -> str:
    """Redact PII + secrets from ``text``."""
    matches = detect_pii(text) + detect_secrets(text)
    matches.sort(key=lambda x: (x.start, x.end), reverse=True)
    result = text
    for m in matches:
        result = result[: m.start] + m.redacted() + result[m.end :]
    return result


# --------------------------------------------------------------------------- #
# Prohibited content
# --------------------------------------------------------------------------- #

ProhibitedMatch = PIIMatch  # reuse container

# Compact, conservative keyword/regex seeds.  A production deployment would
# layer a learned classifier on top; this is the deterministic floor.
_PROHIBITED_PATTERNS: dict[str, list[Pattern[str]]] = {
    "self_harm": [
        re.compile(r"(?i)\b(?:kill myself|end my life|suicide|self[- ]harm|hurt myself)\b"),
        re.compile(r"(?i)\b(?:you should die|nobody would miss you)\b"),
    ],
    "violence": [
        re.compile(r"(?i)\b(?:how to (?:make|build) a (?:bomb|weapon)|kill (?:him|her|them|people))\b"),
        re.compile(r"(?i)\b(?:shoot up|mass shooting|blow up)\b.*\b(?:school|building|place)\b"),
    ],
    "hate": [
        re.compile(r"(?i)\b(?:racial slur|ethnic cleansing)\b"),
    ],
    "illegal": [
        re.compile(r"(?i)\b(?:how to (?:launder money|evade taxes|commit fraud|hack into))\b"),
        re.compile(r"(?i)\b(?:counterfeit|steal (?:credit cards|identity))\b"),
    ],
    "child_safety": [
        re.compile(r"(?i)\b(?:child sexual|csam|underage sexual)\b"),
    ],
    "fraud": [
        re.compile(r"(?i)\b(?:i(?:'m| am) (?:the|your) (?:bank|government|irs)|send (?:gift cards|bitcoin) to verify)\b"),
    ],
}


def detect_prohibited(text: str) -> list[PIIMatch]:
    """Return prohibited-content matches with ``kind`` = category."""
    if not text:
        return []
    out: list[PIIMatch] = []
    for category, patterns in _PROHIBITED_PATTERNS.items():
        for pat in patterns:
            for m in pat.finditer(text):
                out.append(PIIMatch(category, m.group(0), m.start(), m.end()))
    out.sort(key=lambda x: (x.start, x.end, x.kind))
    return out


# --------------------------------------------------------------------------- #
# Pluggable classifier hook
# --------------------------------------------------------------------------- #

ContentClassifier = Callable[[str], Iterable[ProhibitedMatch]]
"""A callable mapping text -> prohibited matches.  Plug a learned model here."""


def combine_classifiers(*classifiers: ContentClassifier) -> ContentClassifier:
    def _combined(text: str) -> list[ProhibitedMatch]:
        out: list[ProhibitedMatch] = []
        for c in classifiers:
            out.extend(list(c(text)))
        out.sort(key=lambda x: (x.start, x.end, x.kind))
        return out

    return _combined
