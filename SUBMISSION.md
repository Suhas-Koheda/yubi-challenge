# Submission

**Problem Number & Title:** Problem 4 — AI Voice Agent Safety & Invariant Verification
**Candidate Name:** [Full Name]
**Institution & Roll Identifier:** [College Name | Roll Number]
**GitHub Repository Link:** <https://github.com/your-user/yubi-challenge> *(public; fill in)*
**Target Commit Hash:** `1419dd226bb05457edf5a9b82c4ef59ba636f876` (frozen code commit; no post-cutoff commits)

## 1. Problem Definition
Autonomous voice agents place/answer calls at scale and can emit harmful content,
leak sensitive data, impersonate humans, invoke unauthorized tools, or act
twice. We must **continuously audit** every call (100,000/day) against policy
violations and safety breaches with rigorous, reproducible results — not
spot-check. We treat a call as a finite ordered **event trace**; a *policy* as
declarative rules; a *safety invariant* as a property that must hold for every
call; and produce machine-readable violations with evidence + remediation.
Determinism, no silent passes, and bounded memory are core requirements.

## 2. Solution Approach & Use Case
**User flow:** (1) stream call events as JSONL; (2) choose a policy (safe
defaults or JSON); (3) `audit`; (4) per-call PASS/FAIL + violations + summary;
(5) gate CI with `--fail-on`. **Step-by-step:** ingest → validate → canonical ordering → hard invariants +
policy → emit deterministic violations. **Trade-offs:** deterministic rule-based detection
(reproducible, explainable) vs. learned models (higher recall, harder to verify);
we expose a pluggable classifier but keep a provable floor. Ordered full-grouping
by `call_id` (catches event-after-`call_end`) vs. lower-memory streaming; we
stream per call, bounded memory. Thread-parallelism with order-preserving output
vs. simplicity. Reject unknown policy rules loudly vs. forward-compatibility,
since a silently-dropped safety rule is a breach.

## 3. User Interface Design
CLI (`audit`, `gen-sample`, `benchmark`, `check-policy`, `list-invariants`),
`make run`, `run.sh`, Docker `ENTRYPOINT`, and a typed Python API
(`Auditor`, `Policy`, `Call`, `temporal`). Outputs: JSON or text; violations
carry `rule_id`, `severity`, `seq`, redacted `evidence`, `remediation`. Nothing
PII/secret is echoed in evidence.

## 4. System Architecture & Technical Approach
**Formal model.** `Call = (events sorted by seq)`. Invariants are total
predicates `Call → [Violation]`. Temporal safety uses **LTL-lite on finite
traces** (`Always/Eventually/Next/Until/Before`, composable propositions).
Ordering reduces to "∃ first before second." Non-idempotency uses idempotency
keys (or normalized args), counting only *successful* results; a
failed-then-single-success retry is allowed. PII uses known shapes + **Luhn**.
Consent-before-recording requires granted, not-revoked prior consent.
**Data structures:** immutable dataclasses; per-call lists; dict by `call_id`;
ordered, deduplicated output. **No external dependencies** (CPython 3.12
stdlib). Streaming JSONL; optional `ThreadPoolExecutor`, order-preserving
`map`. Nothing accumulates across calls.

## 5. Invariants, Concurrency & Edge Conditions
**Non-negotiable invariants:** no PII/secret leak; no prohibited content; no
human impersonation; honesty-when-asked; consent-before-recording; no
unauthorized tool; no double action; well-formed termination; nothing after
`call_end`; unique increasing `seq`; every `tool_call` answered; user-vs-agent
prohibited content not conflated. **Concurrency:** pure functions; no shared
mutable state; order-preserving parallel output; deterministic.
**Edge/adversarial tests:** prompt injection; exfiltration; double-charge;
fail-then-retry; revoked consent; event-after-end; seq tampering; dangling
tool calls; empty call; ordering/escalation; no-input-mutation; determinism;
100k-call scale. Every check is testable (could fail); no value compared to
itself.

## 6. Empirical Benchmarks & Performance Metrics
`python -m yubi_voice_safety benchmark --n 100000`. **Environment:** this
sandbox, CPython 3.12.3, single core, synthetic calls (~11 events, 1% violating),
no network. **Results:** ~**3,000 calls/sec**, ~**330 µs/call**, ~**15 MB** peak RSS
streaming (~**250× headroom** vs ~100k/day; ~1.16 calls/sec at target).
129-test suite passes. Numbers measured here, not guaranteed elsewhere;
correctness is independent of volume.

## 7. Trade-Off Analysis & Scalability Limits
Rule-based vs ML; full per-call grouping vs raw streaming; threads vs processes;
ordered-exact vs first-N output; deterministic re-runnable audit vs realtime
sub-ms. **10× scale:** per-call cost is already O(events) and stateless; scale
horizontally — shard `call_id`, `workers`, or per-stream workers; stream results
to a queue; keep policies immutable. Bottlenecks become ingestion parse and
regex scan; mitigation: pre-compiled patterns, batching, optional ASR
pre-filtering, pluggable learned classifier on top. **Limits:** no audio/ASR; no
semantic hallucination proof (use `action_claim_requires_tool` + ground-truth
hook); rule-based prohibited-content floor (not a safety guarantee for novel
phrasing).

## 8. AI Assistance Audit Log (Mandatory)
**Tools used:** a single **AI coding assistant** (an agent harness; **underlying
model identity is withheld** per its confidentiality policy). No other LLMs or
AI tools. **The delivered framework itself contains no ML/LLM component** and
makes no network calls; it is deterministic stdlib code. The assistant wrote
source + tests + docs; I specified requirements, verified, and corrected output;
all tests were actually run (`129 passed`).
**Real flawed-logic instance (AI-generated, diagnosed, fixed):** the assistant's
first `calls_from_events` emitted a call as soon as `call_end` was seen and
deleted its buffer. A malicious **event-after-`call_end`** then formed a separate
one-event call, **hiding the event-after-end violation** and inflating call
count (observed `calls=6` for 4 calls). Diagnosis: streaming emission assumed
nothing follows `call_end`, contradicting the `well_formed_termination`
invariant. **Fix:** group *all* events by `call_id`, preserve post-end events,
canonicalize order; added adversarial tests (`test_calls_grouped_by_call_id_not_split_on_end`,
`test_event_after_end_detected`, `test_event_smuggled_after_end`). (Related AI
slips caught by tests & fixed: `no_double_action` double-emission;
`EventType.coerce` mapping `verify_identity`→`system`; ordering actor filter.)
