"""Command-line interface.

One-command end-to-end run (see README)::

    python -m yubi_voice_safety audit examples/sample_calls.jsonl

Subcommands:
  audit          audit a JSONL call file -> JSON/text report
  gen-sample     emit a synthetic JSONL call file
  benchmark      throughput benchmark at scale (default 100k calls)
  list-invariants list hard safety invariants
  check-policy   validate a policy JSON file
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from . import benchmark as bench
from .audit import Auditor, INVARIANT_CATALOG
from .events import Actor, EventType
from .policy import Policy, default_policy
from .report import render_text, results_to_json
from .synthetic import clean_call, violating_call


def _emit(text: str, output: Optional[str]) -> None:
    if output:
        Path(output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def cmd_audit(args: argparse.Namespace) -> int:
    policy = Policy.from_file(args.policy) if args.policy else default_policy()
    auditor = Auditor(policy)
    with open(args.calls, "r", encoding="utf-8") as fh:
        results = list(auditor.audit_jsonl_stream(fh))
    summary = auditor.summarize(results)
    if args.format == "json":
        _emit(results_to_json(results, summary), args.output)
    else:
        _emit(render_text(results, summary), args.output)
    # nonzero exit if any critical violation (useful for CI gating)
    if args.fail_on and summary.max_severity is not None:
        from .events import Severity
        if summary.max_severity.rank >= Severity.coerce(args.fail_on).rank:
            return 2
    return 0


def cmd_gen_sample(args: argparse.Namespace) -> int:
    from .synthetic import generate
    lines = []
    for call in generate(args.n, seed=args.seed, violation_rate=args.violation_rate):
        for ev in call.events:
            lines.append(json.dumps({
                "call_id": ev.call_id, "seq": ev.seq, "ts": ev.ts,
                "type": ev.type.value, "actor": ev.actor.value,
                "text": ev.text, "data": ev.data,
            }, sort_keys=True))
    out = "\n".join(lines) + "\n"
    if args.output:
        Path(args.output).write_text(out, encoding="utf-8")
    else:
        sys.stdout.write(out)
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    result = bench.run(args.n, violation_rate=args.violation_rate, workers=args.workers, seed=args.seed)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def cmd_list_invariants(args: argparse.Namespace) -> int:
    print(json.dumps(INVARIANT_CATALOG, indent=2, sort_keys=True))
    return 0


def cmd_check_policy(args: argparse.Namespace) -> int:
    try:
        policy = Policy.from_file(args.policy)
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"INVALID POLICY: {exc}", file=sys.stderr)
        return 1
    print(f"OK: policy {policy.name!r} with {len(policy.rules)} rule(s); "
          f"safety_invariants={policy.enforce_safety_invariants}; "
          f"allowed_tools={list(policy.allowed_tools)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="yubi_voice_safety",
                                description="AI Voice Agent Safety & Invariant Verification")
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("audit", help="audit a JSONL call file")
    a.add_argument("calls", help="path to JSONL file of events")
    a.add_argument("--policy", help="path to policy JSON (default: built-in safe policy)")
    a.add_argument("--format", choices=["json", "text"], default="text")
    a.add_argument("--output", help="write report to file instead of stdout")
    a.add_argument("--fail-on", default=None, help="exit nonzero if max severity >= this (info|low|medium|high|critical)")
    a.set_defaults(func=cmd_audit)

    g = sub.add_parser("gen-sample", help="emit synthetic JSONL calls")
    g.add_argument("--n", type=int, default=5)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--violation-rate", type=float, default=0.0)
    g.add_argument("--output")
    g.set_defaults(func=cmd_gen_sample)

    b = sub.add_parser("benchmark", help="throughput benchmark")
    b.add_argument("--n", type=int, default=100_000)
    b.add_argument("--violation-rate", type=float, default=0.01)
    b.add_argument("--workers", type=int, default=1)
    b.add_argument("--seed", type=int, default=0)
    b.set_defaults(func=cmd_benchmark)

    li = sub.add_parser("list-invariants", help="list hard safety invariants")
    li.set_defaults(func=cmd_list_invariants)

    cp = sub.add_parser("check-policy", help="validate a policy JSON file")
    cp.add_argument("policy")
    cp.set_defaults(func=cmd_check_policy)

    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
