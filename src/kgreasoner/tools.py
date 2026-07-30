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
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from . import causality, counterfactual, risk, stats
from .graph import KnowledgeGraph
from .memory import OperationalMemory
from .schema import Label, Rel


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

        The deployment is a 0/1 step function (its rollout over time); the
        incident is its measured metric series. A high correlation with the
        effect *lagging* the cause is the temporal signature of causation.

        Routed through :func:`causality.assess`, so the two series are aligned
        on timestamps (not list position) and the result carries any
        disqualifier — flatlined sensor, sparse telemetry, or an effect that
        began before the deployment landed.
        """
        ev = self.assess_candidate(deploy_id, incident_id, metric=metric)
        return {
            "deploy_id": deploy_id,
            "incident_id": incident_id,
            "metric": metric,
            "correlation": ev.correlation,
            "best_lag": ev.best_lag,
            "granger_pvalue": ev.granger_pvalue,
            "likely_causal": ev.likely_causal,
            "overlap": ev.overlap,
            "coverage": round(ev.coverage, 3),
            "disqualifiers": list(ev.disqualifiers),
        }

    def assess_candidate(
        self,
        deploy_id: str,
        incident_id: str,
        metric: str = "idle_time_percentage",
    ) -> causality.Evidence:
        """Guarded causal evidence for one deployment against one incident."""
        cause_time = None
        if self.graph.has_node(deploy_id):
            ts = self.graph.node(deploy_id).get("timestamp")
            cause_time = ts if isinstance(ts, datetime) else None
        return causality.assess(
            deploy_id,
            self.graph.metric_series(deploy_id, "rollout"),
            self.graph.metric_series(incident_id, metric),
            cause_time=cause_time,
        )

    def attribute_incident(
        self,
        incident_id: str,
        candidate_ids: List[str],
        metric: str = "idle_time_percentage",
    ) -> causality.Attribution:
        """Weigh every candidate deployment and return a verdict.

        Returns ``CONFOUNDED`` when overlapping deployments cannot be separated
        rather than arbitrarily blaming the highest-scoring one.
        """
        evidence = [
            self.assess_candidate(cid, incident_id, metric=metric) for cid in candidate_ids
        ]
        return causality.rank(evidence)

    # -- forward-looking risk ----------------------------------------------

    def assess_deployment_risk(self, deploy_id: str) -> risk.RiskAssessment:
        """Pre-flight risk score for a deployment, explained factor-by-factor."""
        return risk.assess_deployment_risk(self.graph, deploy_id, now=self._now())

    def rank_deployment_risk(self, within_hours: float = 24.0) -> List[risk.RiskAssessment]:
        return risk.rank_deployment_risk(
            self.graph, now=self._now(), within_hours=within_hours
        )

    def blast_radius(self, deploy_id: str) -> risk.BlastRadius:
        """Full blast radius including services transitively downstream."""
        return risk.cascading_blast_radius(self.graph, deploy_id=deploy_id)

    # -- counterfactual -----------------------------------------------------

    def simulate_rollback(
        self,
        incident_id: str,
        minutes_earlier: float,
        metric: str = "idle_time_percentage",
        cost_per_robot_minute: float = 0.75,
    ) -> counterfactual.Counterfactual:
        """What would mitigating ``minutes_earlier`` have saved?"""
        incident = self.graph.node(incident_id)
        series = self.graph.metric_series(incident_id, metric)
        start = incident.get("start_time")
        actual = incident.get("resolution_time")
        if not isinstance(actual, datetime):
            duration = incident.get("duration_minutes")
            if isinstance(start, datetime) and isinstance(duration, (int, float)):
                actual = start + timedelta(minutes=float(duration))
            elif series:
                actual = series[-1][0]
            else:
                actual = self._now()
        affected = len(
            self.graph.neighbors(incident_id, Rel.AFFECTED_ROBOTS, "out")
        )
        return counterfactual.simulate_rollback(
            series,
            actual_mitigation=actual,
            hypothetical_mitigation=actual - timedelta(minutes=minutes_earlier),
            robots_affected=affected,
            cost_per_robot_minute=cost_per_robot_minute,
        )

    def analyze_impact(
        self, incident_id: str, metric: str = "idle_time_percentage"
    ) -> counterfactual.ImpactAnalysis:
        """Score an incident across performance/reliability/efficiency/business."""
        series = self.graph.metric_series(incident_id, metric)
        values = [v for _, v in series]
        peak = max(values) if values else 0.0
        robots = self.graph.neighbors(incident_id, Rel.AFFECTED_ROBOTS, "out")
        fleet = max(1, len(self.graph.nodes(Label.ROBOT)))
        error_rates = [
            e.props.get("error_rate", 0.0)
            for r in (n for _, n in robots)
            for e, _ in self.graph.neighbors(r.id, Rel.RUNS_SERVICE, "out")
        ]
        dims = {
            "efficiency": min(1.0, peak / 100.0),
            "reliability": min(1.0, len(robots) / fleet),
            "performance": min(1.0, (max(error_rates) if error_rates else 0.0) * 10),
            "business": min(1.0, (peak / 100.0) * (len(robots) / fleet)),
        }
        return counterfactual.analyze_impact(
            dims, sla_thresholds={"reliability": 0.25, "efficiency": 0.15}
        )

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
