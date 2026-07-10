"""Reasoning tools that operate over the graph, memory and statistics.

These are the concrete implementations behind the LLM agent's tool surface
described in the design document (``find_recent_deployments``,
``trace_incident_impact``, ``calculate_correlation``,
``retrieve_similar_incidents``). Bundling them in one context object keeps the
agent (and any future LLM tool-calling layer) decoupled from the storage
backends.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from . import stats
from .graph import KnowledgeGraph
from .memory import OperationalMemory
from .schema import Label


@dataclass
class OpsContext:
    """Bundles the structured graph and unstructured memory for the tools."""

    graph: KnowledgeGraph
    memory: OperationalMemory
    now: Optional[datetime] = None

    def _now(self) -> datetime:
        return self.now or datetime.utcnow()

    # -- tools --------------------------------------------------------------

    def find_recent_deployments(self, time_window_hours: float) -> List[Dict[str, Any]]:
        deployments = self.graph.recent_deployments(time_window_hours, self._now())
        return [{"deploy_id": d.id, **d.props} for d in deployments]

    def search_incidents(
        self, incident_type: Optional[str] = None, since: Optional[datetime] = None
    ) -> List[Dict[str, Any]]:
        incidents = self.graph.incidents(incident_type=incident_type, since=since)
        return [{"incident_id": i.id, **i.props} for i in incidents]

    def trace_incident_impact(self, incident_id: str) -> Dict[str, Any]:
        result = self.graph.trace_incident_impact(incident_id)
        return {
            "incident_id": incident_id,
            "affected_robots": [r.id for r in result["affected_robots"]],
            "affected_robot_count": len(result["affected_robots"]),
            "models": [{"model_id": m.id, **m.props} for m in result["models"]],
            "deployments": [{"deploy_id": d.id, **d.props} for d in result["deployments"]],
        }

    def calculate_correlation(
        self, deploy_id: str, incident_id: str, metric: str = "idle_time_percentage"
    ) -> Dict[str, Any]:
        """Correlate a deployment's rollout signal with an incident metric.

        The deployment is represented as a 0/1 step function (its rollout over
        time); the incident is represented by its measured metric series. A high
        correlation with the effect lagging the cause is the temporal signature
        of the deployment causing the incident.
        """
        cause = self.graph.metric_values(deploy_id, "rollout")
        effect = self.graph.metric_values(incident_id, metric)
        result = stats.temporal_causality(cause, effect)
        result["deploy_id"] = deploy_id
        result["incident_id"] = incident_id
        result["metric"] = metric
        return result

    def retrieve_similar_incidents(self, symptom: str, limit: int = 3) -> List[Dict[str, Any]]:
        hits = self.memory.search(symptom, limit=limit)
        return [
            {"doc_id": h.id, "similarity": round(h.score, 3), "text": h.text, **h.payload}
            for h in hits
        ]

    # -- helpers used when assembling LLM context ---------------------------

    def graph_context(self, incident_id: str, max_hops: int = 3) -> List[str]:
        """Render the k-hop neighbourhood of an incident as readable paths."""
        paths = self.graph.neighborhood(incident_id, max_hops=max_hops)
        rendered = []
        for path in paths:
            parts = []
            for edge in path:
                parts.append(f"({edge.src})-[{edge.rel.value}]->({edge.dst})")
            rendered.append(" ".join(parts))
        # De-duplicate while preserving order and cap the size.
        seen = set()
        unique = []
        for r in rendered:
            if r not in seen:
                seen.add(r)
                unique.append(r)
        return unique[:20]
