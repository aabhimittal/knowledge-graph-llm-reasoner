"""The graph-reasoning agent: structured causal reasoning over ops data.

This reproduces the agent reasoning loop from the design document. Rather than
depend on a live LLM to *drive* the loop (which would make the demo
non-deterministic and require credentials), the agent runs an explicit,
inspectable multi-step reasoning trace that combines:

  1. graph traversal (recent deployments, incident impact),
  2. statistical attribution (correlation + temporal causality),
  3. RAG retrieval of similar historical incidents.

It emits a structured :class:`ReasoningResult`. Natural-language *synthesis* of
that result is delegated to an optional LLM (see :mod:`kgreasoner.llm`); when no
LLM is configured a deterministic template is used so the package works
offline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .tools import OpsContext


@dataclass
class ReasoningStep:
    thought: str
    action: str
    observation: str


@dataclass
class ReasoningResult:
    query: str
    steps: List[ReasoningStep] = field(default_factory=list)
    root_cause: Optional[Dict[str, Any]] = None
    confidence: float = 0.0
    recommended_actions: List[str] = field(default_factory=list)
    answer: str = ""

    def format_trace(self) -> str:
        lines = []
        for i, s in enumerate(self.steps, 1):
            lines.append(f"Thought {i}: {s.thought}")
            lines.append(f"Action: {s.action}")
            lines.append(f"Observation: {s.observation}")
            lines.append("")
        return "\n".join(lines).rstrip()


# A synthesiser turns a completed ReasoningResult into a final answer string.
Synthesizer = Callable[[ReasoningResult, OpsContext], str]


class GraphReasoningAgent:
    """Runs the multi-step causal reasoning loop over an :class:`OpsContext`."""

    def __init__(self, ctx: OpsContext, synthesizer: Optional[Synthesizer] = None) -> None:
        self.ctx = ctx
        self.synthesizer = synthesizer or default_synthesizer

    def diagnose_idle_time(
        self,
        query: str,
        time_window_hours: float = 168.0,
        incident_type: str = "idle_time_spike",
    ) -> ReasoningResult:
        """Diagnose which deployment caused an idle-time spike.

        This is the flagship reasoning flow from the design document's worked
        example ("Which model deploy caused increased robot idle time?").
        """
        result = ReasoningResult(query=query)

        # Step 1: recent deployments in scope.
        deployments = self.ctx.find_recent_deployments(time_window_hours)
        result.steps.append(
            ReasoningStep(
                thought="Find candidate deployments in the time window.",
                action=f"find_recent_deployments(time_window_hours={time_window_hours})",
                observation=f"Found {len(deployments)} deployment(s).",
            )
        )

        # Step 2: idle-time incidents in scope.
        incidents = self.ctx.search_incidents(incident_type=incident_type)
        result.steps.append(
            ReasoningStep(
                thought="Find incidents matching the reported symptom.",
                action=f"search_incidents(type={incident_type!r})",
                observation=f"Found {len(incidents)} incident(s).",
            )
        )

        if not incidents:
            result.answer = "No matching incidents found in the knowledge graph."
            return result

        # Step 3+4: for each incident, trace impact and score every candidate
        # deployment by temporal causality. Keep the strongest overall.
        best: Optional[Dict[str, Any]] = None
        for incident in incidents:
            impact = self.ctx.trace_incident_impact(incident["incident_id"])
            result.steps.append(
                ReasoningStep(
                    thought=f"Trace blast radius of {incident['incident_id']}.",
                    action=f"trace_incident_impact({incident['incident_id']!r})",
                    observation=(
                        f"Affected {impact['affected_robot_count']} robot(s); "
                        f"candidate deployments: "
                        f"{[d['deploy_id'] for d in impact['deployments']]}."
                    ),
                )
            )
            candidate_ids = {d["deploy_id"] for d in impact["deployments"]}
            candidate_ids |= {d["deploy_id"] for d in deployments}
            for deploy_id in candidate_ids:
                corr = self.ctx.calculate_correlation(deploy_id, incident["incident_id"])
                result.steps.append(
                    ReasoningStep(
                        thought="Test whether deployment timing explains the spike.",
                        action=(
                            f"calculate_correlation({deploy_id!r}, "
                            f"{incident['incident_id']!r})"
                        ),
                        observation=(
                            f"correlation={corr['correlation']:.2f}, "
                            f"granger_pvalue={corr['granger_pvalue']:.3f}, "
                            f"likely_causal={corr['likely_causal']}"
                        ),
                    )
                )
                score = corr["correlation"] if corr["likely_causal"] else corr["correlation"] / 2
                if best is None or score > best["_score"]:
                    best = {
                        "_score": score,
                        "deploy_id": deploy_id,
                        "incident_id": incident["incident_id"],
                        "correlation": corr["correlation"],
                        "granger_pvalue": corr["granger_pvalue"],
                        "likely_causal": corr["likely_causal"],
                        "affected_robot_count": impact["affected_robot_count"],
                        "deployment": next(
                            (d for d in deployments if d["deploy_id"] == deploy_id),
                            {"deploy_id": deploy_id},
                        ),
                    }

        # Step 5: retrieve similar historical incidents from RAG memory.
        similar = self.ctx.retrieve_similar_incidents(query, limit=3)
        result.steps.append(
            ReasoningStep(
                thought="Look for similar past incidents and their resolutions.",
                action="retrieve_similar_incidents(<symptom>)",
                observation=(
                    f"Top match: {similar[0]['doc_id']} "
                    f"(similarity={similar[0]['similarity']})"
                    if similar
                    else "No similar incidents in memory."
                ),
            )
        )

        if best is not None:
            best["similar_incidents"] = similar
            result.root_cause = best
            result.confidence = _confidence(best)
            result.recommended_actions = _recommendations(best, similar)

        result.answer = self.synthesizer(result, self.ctx)
        return result


def _confidence(best: Dict[str, Any]) -> float:
    """Blend correlation strength and causality significance into 0..1."""
    corr = max(0.0, min(1.0, abs(best["correlation"])))
    sig = 1.0 - min(1.0, best["granger_pvalue"] / 0.05) * 0.3
    boost = 1.0 if best["likely_causal"] else 0.7
    return round(min(0.99, corr * sig * boost), 2)


def _recommendations(best: Dict[str, Any], similar: List[Dict[str, Any]]) -> List[str]:
    dep = best["deployment"]
    model = dep.get("model_name") or dep.get("model_id") or "the deployed model"
    actions = [
        f"Immediate: roll back {dep['deploy_id']} ({model}) or restore the previous version.",
    ]
    # If a similar past incident recorded a resolution, surface it.
    for s in similar:
        if s.get("resolution"):
            actions.append(f"Short-term: {s['resolution']} (worked for {s['doc_id']}).")
            break
    actions.append(
        "Long-term: add canary deployment testing for this model family before full rollout."
    )
    return actions


def default_synthesizer(result: ReasoningResult, ctx: OpsContext) -> str:
    """Deterministic, offline natural-language synthesis of the diagnosis."""
    rc = result.root_cause
    if not rc:
        return "Unable to attribute the symptom to a specific deployment."
    dep = rc["deployment"]
    model = dep.get("model_name") or dep.get("model_id") or "unknown model"
    lines = [
        f"Root cause identified ({int(result.confidence * 100)}% confidence): "
        f"deployment {rc['deploy_id']} of {model} caused the idle-time spike "
        f"in incident {rc['incident_id']}.",
        "",
        "Evidence:",
        f"  - Statistical correlation r={rc['correlation']:.2f}",
        f"  - Temporal-causality p-value={rc['granger_pvalue']:.3f} "
        f"({'causal' if rc['likely_causal'] else 'inconclusive'})",
        f"  - Blast radius: {rc['affected_robot_count']} robot(s)",
    ]
    for s in rc.get("similar_incidents", [])[:1]:
        lines.append(f"  - Similar past incident: {s['doc_id']}")
    if result.recommended_actions:
        lines.append("")
        lines.append("Recommended actions:")
        for i, a in enumerate(result.recommended_actions, 1):
            lines.append(f"  {i}. {a}")
    return "\n".join(lines)
