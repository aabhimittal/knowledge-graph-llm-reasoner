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

    args = parser.parse_args(argv)

    if args.command == "ask":
        return _run(args.query, args.llm, show_trace=not args.no_trace)
    if args.command == "demo":
        return _run(
            "Why are warehouse robots experiencing more idle time since yesterday?",
            args.llm,
            show_trace=True,
        )
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
