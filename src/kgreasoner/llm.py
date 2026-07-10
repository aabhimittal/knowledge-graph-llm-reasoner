"""Optional LLM synthesis of the reasoning result using Claude.

The knowledge graph and statistics provide *factual grounding*; the LLM turns
the structured evidence into a fluent, operator-facing explanation. This is the
"LLM reasoning" half of the design document.

The dependency on the ``anthropic`` SDK is optional and lazy: if the SDK is not
installed or no credentials are configured, :func:`build_synthesizer` returns
``None`` and callers fall back to the deterministic template in
:mod:`kgreasoner.agent`.

Model choice: Claude Opus 4.8 (``claude-opus-4-8``) with adaptive thinking,
Anthropic's most capable model for this kind of causal reasoning.
"""

from __future__ import annotations

import json
from typing import Optional

from .agent import ReasoningResult
from .tools import OpsContext

DEFAULT_MODEL = "claude-opus-4-8"

_SYSTEM_PROMPT = (
    "You are an SRE co-pilot for a robotics fleet. You are given a structured "
    "causal diagnosis produced by a knowledge-graph + statistics pipeline, "
    "plus graph context and similar historical incidents retrieved via RAG. "
    "Explain the root cause to an on-call operator: lead with the conclusion "
    "and confidence, then the supporting evidence, then concrete recommended "
    "actions. Ground every claim in the provided evidence; do not invent "
    "entities, metrics, or numbers that are not present."
)


def build_synthesizer(model: str = DEFAULT_MODEL):
    """Return an LLM synthesizer callable, or ``None`` if unavailable.

    The returned callable matches the :data:`kgreasoner.agent.Synthesizer`
    signature ``(ReasoningResult, OpsContext) -> str``.
    """
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return None

    try:
        client = anthropic.Anthropic()  # resolves credentials from the environment
    except Exception:
        return None

    def synthesize(result: ReasoningResult, ctx: OpsContext) -> str:
        prompt = _build_prompt(result, ctx)
        try:
            with client.messages.stream(
                model=model,
                max_tokens=1024,
                thinking={"type": "adaptive"},
                system=_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                message = stream.get_final_message()
        except Exception as exc:  # network / auth / rate-limit — degrade gracefully
            from .agent import default_synthesizer

            return default_synthesizer(result, ctx) + f"\n\n[LLM synthesis unavailable: {exc}]"
        return "".join(
            block.text for block in message.content if getattr(block, "type", "") == "text"
        ).strip()

    return synthesize


def _build_prompt(result: ReasoningResult, ctx: OpsContext) -> str:
    rc = result.root_cause or {}
    graph_paths = []
    if rc.get("incident_id"):
        graph_paths = ctx.graph_context(rc["incident_id"], max_hops=2)
    payload = {
        "query": result.query,
        "diagnosis": {
            "root_cause": {k: v for k, v in rc.items() if not k.startswith("_")},
            "confidence": result.confidence,
            "recommended_actions": result.recommended_actions,
        },
        "reasoning_trace": [
            {"thought": s.thought, "action": s.action, "observation": s.observation}
            for s in result.steps
        ],
        "graph_context": graph_paths,
    }
    return (
        "Operator question:\n"
        f"{result.query}\n\n"
        "Structured evidence (JSON):\n"
        f"{json.dumps(payload, indent=2, default=str)}\n\n"
        "Write the operator-facing root-cause explanation now."
    )
