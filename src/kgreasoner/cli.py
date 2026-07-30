"""Command-line entry point for the reasoner.

Usage:
    python -m kgreasoner.cli ask "Why are warehouse robots idling more since yesterday?"
    python -m kgreasoner.cli ask "..." --llm        # use Claude for synthesis
    python -m kgreasoner.cli demo                    # run the built-in scenario
"""

from __future__ import annotations

import argparse
import sys

from .agent import GraphReasoningAgent
from .seed import build_world


def _run(query: str, use_llm: bool, show_trace: bool) -> int:
    ctx = build_world()

    synthesizer = None
    if use_llm:
        from .llm import build_synthesizer

        synthesizer = build_synthesizer()
        if synthesizer is None:
            print(
                "[warn] LLM synthesis unavailable (anthropic SDK or credentials "
                "missing); falling back to the deterministic synthesizer.\n",
                file=sys.stderr,
            )

    agent = GraphReasoningAgent(ctx, synthesizer=synthesizer)
    result = agent.diagnose_idle_time(query)

    if show_trace:
        print("=== Reasoning trace ===")
        print(result.format_trace())
        print()
    print("=== Answer ===")
    print(result.answer)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="kgreasoner", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="Ask a diagnostic question.")
    ask.add_argument("query", help="The operator question.")
    ask.add_argument("--llm", action="store_true", help="Use Claude for final synthesis.")
    ask.add_argument("--no-trace", action="store_true", help="Hide the reasoning trace.")

    demo = sub.add_parser("demo", help="Run the built-in warehouse scenario.")
    demo.add_argument("--llm", action="store_true", help="Use Claude for final synthesis.")

    risk_p = sub.add_parser("risk", help="Pre-flight risk-rank recent deployments.")
    risk_p.add_argument("--hours", type=float, default=24.0, help="Lookback window.")

    what = sub.add_parser("whatif", help="Counterfactual: mitigate N minutes earlier.")
    what.add_argument("incident_id", nargs="?", default="INC-4729")
    what.add_argument("--minutes", type=float, default=60.0, help="How much earlier.")

    args = parser.parse_args(argv)

    if args.command == "ask":
        return _run(args.query, args.llm, show_trace=not args.no_trace)
    if args.command == "demo":
        return _run(
            "Why are warehouse robots experiencing more idle time since yesterday?",
            args.llm,
            show_trace=True,
        )
    if args.command == "risk":
        return _risk(args.hours)
    if args.command == "whatif":
        return _whatif(args.incident_id, args.minutes)
    parser.error("unknown command")
    return 2


def _risk(hours: float) -> int:
    ctx = build_world()
    print(f"=== Deployment risk (last {hours:g}h, most dangerous first) ===")
    for assessment in ctx.rank_deployment_risk(within_hours=hours):
        print(assessment.explain())
        radius = ctx.blast_radius(assessment.deploy_id)
        if radius.dependent_services:
            print(
                f"  cascade: {sorted(radius.origin_services)} -> "
                f"{sorted(radius.dependent_services)} "
                f"({len(radius.robots)} robots reachable)"
            )
        print()
    return 0


def _whatif(incident_id: str, minutes: float) -> int:
    ctx = build_world()
    cf = ctx.simulate_rollback(incident_id, minutes_earlier=minutes)
    print(f"=== Counterfactual for {incident_id} ===")
    print(cf.summary())
    for note in cf.notes:
        print(f"  note: {note}")
    print()
    print(ctx.analyze_impact(incident_id).explain())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
