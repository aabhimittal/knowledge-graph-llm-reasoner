"""End-to-end walk-through of the warehouse idle-time diagnosis.

Run it with:

    python examples/warehouse_idle_time.py

It builds the synthetic world, runs the graph-reasoning agent, and prints the
full reasoning trace plus the synthesised answer. Pass ``--llm`` to route the
final synthesis through Claude (requires ``pip install .[llm]`` and Anthropic
credentials).
"""

import os
import sys

# Allow running from a fresh checkout without `pip install`.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from kgreasoner import GraphReasoningAgent, build_world  # noqa: E402


def main() -> None:
    use_llm = "--llm" in sys.argv
    ctx = build_world()

    synthesizer = None
    if use_llm:
        from kgreasoner.llm import build_synthesizer

        synthesizer = build_synthesizer()

    agent = GraphReasoningAgent(ctx, synthesizer=synthesizer)
    result = agent.diagnose_idle_time(
        "Why are warehouse robots experiencing 20% more idle time since yesterday?"
    )

    print(result.format_trace())
    print("\n" + "=" * 60 + "\n")
    print(result.answer)


if __name__ == "__main__":
    main()
