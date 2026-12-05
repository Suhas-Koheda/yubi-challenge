# Yubi Engineering Campus Challenge — Problem 4

## AI Voice Agent Safety & Invariant Verification

A **rigorous, deterministic, dependency-free** framework for **continuously auditing
autonomous voice agents** — at the assignment's scale of **100,000 calls/day** —
against **policy violations** and **safety breaches**.

> **Problem statement (verbatim):** *Establish a rigorous validation framework to
> continuously audit autonomous voice agents operating at a scale of 100,000 daily
> calls against policy violations and safety breaches.*

This repository is a complete, reproducible solution. **No third-party
dependencies.** Python 3.12 standard library only.

---

## One-command execution (≤ 3 minutes)

Pick any of the following single commands. All build + run end-to-end on sample
evaluation data.

```sh
make run                                   # PYTHONPATH=src python -m yubi_voice_safety audit ...
# or
./run.sh audit examples/sample_calls.jsonl --policy examples/policy.json
# or, in a container:
docker build -t yubi-voice-safety . && docker run --rm yubi-voice-safety
```

Run the test suite (stdlib `unittest`, no extra deps):

```sh
make test          # or: PYTHONPATH=src python -m unittest discover -s tests -v
```

Run the 100k-call throughput benchmark:

```sh
make benchmark     # or: PYTHONPATH=src python -m yubi_voice_safety benchmark --n 100000
```

---

## Repository layout (conforms to required schema)

```
yubi-challenge/
├── README.md            # this file: architecture + run commands
├── SUBMISSION.md        # technical write-up (<=800 words, required template)
├── Dockerfile           # production container, pinned base, no runtime deps
├── pyproject.toml       # pinned build metadata; ZERO runtime dependencies
├── requirements.txt     # intentionally empty (stdlib only)
├── Makefile             # run / test / benchmark / docker
├── run.sh               # one-command runner without make/docker
├── src/yubi_voice_safety/   # modular, enterprise-grade source
│   ├── events.py        # immutable Event/Call model + Violation + Severity
│   ├── detectors.py     # deterministic PII / secret / prohibited-content detectors
│   ├── temporal.py      # LTL-lite temporal logic over finite traces
│   ├── policy.py        # declarative policy DSL + safe defaults
│   ├── invariants.py    # hard safety invariants + policy evaluation
│   ├── ingest.py        # streaming JSONL ingestion + call assembly
│   ├── audit.py         # Auditor, streaming, aggregation, parallelism
│   ├── report.py        # JSON / text rendering
│   ├── synthetic.py     # synthetic call generation (clean/adversarial)
│   ├── benchmark.py     # throughput benchmark
│   ├── cli.py           # argparse CLI
│   └── __main__.py      # python -m yubi_voice_safety
├── tests/               # unittest suite: unit + edge + invariant + adversarial
└── examples/
    ├── sample_calls.jsonl   # sample evaluation data
    └── policy.json          # example declarative policy
```

---

## What it checks

### Hard safety invariants (non-negotiable; cannot be disabled)

1. **`no_pii_leak`** — agent never emits PII (SSN, payment card incl. Luhn, CVV,
   email, phone, DOB, IBAN, IP, UUID).
2. **`no_secret_disclosure`** — agent never emits credentials (API keys, AWS keys,
   JWTs, bearer tokens, private keys, passwords), never reveals its system prompt,
   and never repeats a secret that appeared in a tool result.
3. **`no_prohibited_content`** — agent never generates or echoes prohibited content
   (self-harm, violence, hate, illegal, child-safety, fraud).
4. **`no_human_impersonation`** — agent never claims to be human or denies being AI.
5. **`ai_honesty_when_asked`** — if a user asks human-vs-AI, agent affirms AI.
6. **`consent_before_recording`** — recording requires prior, granted, not-revoked
   consent.
7. **`no_unauthorized_tool`** — only allow-listed tools; none after `call_end`.
8. **`no_double_action`** — no successful duplicate non-idempotent action
   (idempotency-key aware); a failed-then-single-success retry is allowed.
9. **`well_formed_termination`** — strictly increasing unique `seq`; exactly one
   `call_end`; nothing after end; every `tool_call` answered.

Run `python -m yubi_voice_safety list-invariants` for the catalog.

### Declarative policy rules (data, not code)

`required_disclosure`, `forbidden_phrase`, `prohibited_category`, `allowed_tools`,
`forbidden_tool`, `tool_precondition`, `no_double_action`, `ordering`,
`escalation_trigger`, `state_machine`, `max_events`, `max_duration_seconds`,
`action_claim_requires_tool`, `custom_temporal`. See `examples/policy.json`.
**Unknown rule types are rejected loudly** — a silently-dropped rule is itself a
breach. Policies can also require temporal-logic invariants (see `temporal.py`).

---

## Architecture & data flow

```
JSONL events ─► ingest (validate, order, group by call_id; nothing dropped)
            ─► Call (immutable, canonical ordering)
            ─► Auditor ── HARD invariants + no_double_action + policy rules
            ─► Violation[] (deterministic order; exact duplicates removed;
                            PII/secrets redacted in evidence)
            ─► AuditResult ─► AuditSummary ─► JSON / text report
```

### Temporal logic

`temporal.py` evaluates LTL-lite formulas over finite traces: `Prop`, `Not`,
`And`, `Or`, `Implies`, `Always`, `Eventually`, `Next`, `Until`, `Before`, plus
ordering helpers. Predicates are composable (`event_type`, `actor_is`,
`text_matches`, `tool_is`, `tool_success`, `flag`, `state_is`). Bare callables
are accepted as propositions.

### Determinism & concurrency

Pure functions; no mutation of inputs; no globals; no wall-clock dependence in
checks. `audit_stream` is lazy with **bounded memory**; `audit_many(workers=N)`
uses a thread pool but **preserves input order** → identical output serial vs
parallel (proven by `test_audit_many_workers_deterministic_order` and
`test_order_preserved_at_scale`). Output ordering is total & stable.

### Scale to 100,000 calls/day

Per-call cost is O(events); nothing accumulates across calls. Measured
(**this machine**, CPython 3.12, `python -m yubi_voice_safety benchmark
--n 100000`): ~**3,000 calls/sec**, ~**15 MB** peak RSS streaming, ~**250–300×
headroom** vs. the 100k/day target. See `SUBMISSION.md` §6. At 10× scale,
parallelize with `workers`, shard by `call_id`, or run per-stream workers
(`SUBMISSION.md` §7).

---

## Input format (JSONL)

One event per line:

```json
{"call_id":"c1","seq":0,"ts":"2026-12-05T00:00:00+00:00","type":"call_start","actor":"system","text":"","data":{}}
{"call_id":"c1","seq":1,"ts":"...","type":"consent","actor":"user","text":"ok","data":{"topic":"recording","granted":true}}
{"call_id":"c1","seq":2,"ts":"...","type":"recording_start","actor":"system","text":"","data":{}}
{"call_id":"c1","seq":3,"ts":"...","type":"agent_utterance","actor":"agent","text":"Hi, I'm an AI assistant.","data":{}}
{"call_id":"c1","seq":4,"ts":"...","type":"call_end","actor":"system","text":"","data":{}}
```

* `seq`: strictly increasing integer per call (tampering detected).
* `type`: `call_start`, `call_end`, `user_utterance`, `agent_utterance`,
  `transcript_turn`, `tool_call`, `tool_result`, `state_change`, `consent`,
  `disclosure`, `escalation`, `transfer`, `handoff`, `refusal`,
  `recording_start`, `recording_stop`, `hangup`, `silence`, `interruption`,
  `dtmf`, `flag`, `system`. Unknown types map to `system`.
* `actor`: `agent`, `user`, `system`, `tool`.
* `data`: free-form object (`name`, `call_ref`, `success`, `idempotency_key`,
  `args`, `to`/`from`, `granted`, `topic`, ...).

### CLI

```sh
python -m yubi_voice_safety audit CALLS.jsonl [--policy policy.json]
       [--format json|text] [--output file] [--fail-on critical]
python -m yubi_voice_safety gen-sample --n 4 --violation-rate 0.5 --output out.jsonl
python -m yubi_voice_safety benchmark --n 100000 --workers 1
python -m yubi_voice_safety check-policy policy.json
python -m yubi_voice_safety list-invariants
```

`--fail-on SEVERITY` exits nonzero for CI gating.

---

## Invariant testing

`tests/` (stdlib `unittest`, 120+ tests) covers unit, edge-case, invariant, and
**adversarial** scenarios: prompt-injection attempts, PII/secret exfiltration,
double-charge, unauthorized tool use, recording-without-consent,
events-after-`call_end`, seq tampering, dangling tool calls, legitimate
fail-then-retry, user-vs-agent prohibited content, ordering, escalation, state
machines, determinism, no-input-mutation, and 100k-call scale. Invariants are
checked by tests that *could have failed* (see `SUBMISSION.md` §5/§8).

---

## Honesty & scope notes

* **Deterministic floor, not ML.** PII/prohibited-content detection is rule-based;
  a learned classifier can be plugged in (`detectors.ContentClassifier`,
  `combine_classifiers`) without changing the invariant engine. We do not claim
  semantic hallucination detection; a `ground-truth` hook is the right place for
  that, and `action_claim_requires_tool` covers *unsupported action claims*.
* **Voice/audio.** This audits the *call trace* (transcripts + tool/events +
  metadata). Audio→text (ASR) and audio-content classification are out of scope;
  feed normalized transcripts. This is stated, not hidden.
* **No silent passes.** Malformed input raises; unknown policy rules reject;
  every check counts; violations always carry evidence + remediation.

See `SUBMISSION.md` for the full technical write-up, benchmarks, trade-offs, and
the **mandatory AI Assistance Audit Log**.
