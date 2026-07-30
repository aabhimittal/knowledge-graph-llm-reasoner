"""Forward-looking risk: score a deployment *before* it breaks the fleet.

Root-cause analysis is retrospective. The graph also encodes everything needed
to predict trouble ahead of time — which is where the operational value is:

1. **Pre-flight deployment risk.** An untested pre-release model whose family
   already caused a P0 is not a gamble you take on 127 robots at once. Each
   risk factor is a graph query, and the score is explainable factor-by-factor
   rather than an opaque number.

2. **Cascading blast radius.** Fleet services form a dependency chain
   (navigation needs localization needs perception). A failure does not stop at
   the service that broke; it propagates to everything downstream of it. The
   naive blast radius ("robots running the failed service") systematically
   under-counts the real impact.

Both are graph-structural, so they work for a service that has never failed
before — no historical metrics required.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set

from .graph import KnowledgeGraph
from .schema import Label, Rel

# Version strings that indicate a pre-release build.
_PRERELEASE = re.compile(r"(alpha|beta|rc|dev|snapshot|nightly|pre)", re.IGNORECASE)
# Incident severities treated as fleet-critical history.
_CRITICAL = {"P0", "P1"}


@dataclass
class RiskFactor:
    name: str
    weight: float
    detail: str


@dataclass
class RiskAssessment:
    deploy_id: str
    score: float
    level: str
    factors: List[RiskFactor] = field(default_factory=list)
    blast_radius: int = 0
    recommendations: List[str] = field(default_factory=list)

    def explain(self) -> str:
        lines = [f"{self.deploy_id}: {self.level} risk (score {self.score:.2f})"]
        for f in self.factors:
            lines.append(f"  [+{f.weight:.2f}] {f.name}: {f.detail}")
        if not self.factors:
            lines.append("  no elevated risk factors detected")
        for r in self.recommendations:
            lines.append(f"  -> {r}")
        return "\n".join(lines)


def _level(score: float) -> str:
    if score >= 0.7:
        return "CRITICAL"
    if score >= 0.45:
        return "HIGH"
    if score >= 0.2:
        return "MODERATE"
    return "LOW"


def assess_deployment_risk(
    graph: KnowledgeGraph,
    deploy_id: str,
    *,
    now: Optional[datetime] = None,
    change_window: timedelta = timedelta(hours=6),
    fleet_size: Optional[int] = None,
) -> RiskAssessment:
    """Score a deployment's risk from graph structure and incident history."""
    dep = graph.node(deploy_id)
    factors: List[RiskFactor] = []
    recs: List[str] = []

    models = [n for _, n in graph.neighbors(deploy_id, Rel.DEPLOYED_MODEL, "out")]

    # Factor 1: shipped without canary validation.
    canaries = [
        n
        for _, n in graph.neighbors(deploy_id, Rel.TESTED_ON, "out")
        if n.label in (Label.CANARY_ROBOT, Label.ROBOT)
    ]
    if not canaries:
        factors.append(
            RiskFactor("no_canary", 0.30, "no TESTED_ON canary before rollout")
        )
        recs.append("Validate on a canary robot before fleet-wide rollout.")

    # Factor 2: pre-release version reaching production.
    for m in models:
        version = str(m.get("version", ""))
        if _PRERELEASE.search(version) or _PRERELEASE.search(str(m.get("model_name", ""))):
            factors.append(
                RiskFactor("prerelease_version", 0.25, f"{m.id} version {version!r}")
            )
            recs.append(f"Promote {m.id} to a stable version before production rollout.")
            break

    # Factor 3: this model family has caused critical incidents before.
    for m in models:
        family = m.get("model_name")
        prior = _family_incident_history(graph, family) if family else []
        critical = [i for i in prior if str(i.get("severity", "")).upper() in _CRITICAL]
        if critical:
            weight = min(0.35, 0.15 * len(critical))
            factors.append(
                RiskFactor(
                    "family_incident_history",
                    weight,
                    f"model family {family!r} linked to {len(critical)} "
                    f"prior {'/'.join(sorted(_CRITICAL))} incident(s): "
                    f"{[i.id for i in critical]}",
                )
            )
            recs.append(
                f"Review the {family!r} regression that caused "
                f"{critical[0].id} before shipping."
            )
            break

    # Factor 4: rollback is not available — no escape hatch.
    if dep.get("rollback_available") is False:
        factors.append(
            RiskFactor("no_rollback", 0.20, "rollback_available=False; no escape hatch")
        )
        recs.append("Ensure a rollback path exists before rollout.")

    # Factor 5: concurrent change congestion. Overlapping deployments make any
    # resulting incident confounded and un-attributable (see causality.rank).
    concurrent = _concurrent_deployments(graph, dep, change_window, now)
    if concurrent:
        factors.append(
            RiskFactor(
                "concurrent_changes",
                min(0.20, 0.07 * len(concurrent)),
                f"{len(concurrent)} other deployment(s) in the same "
                f"{int(change_window.total_seconds() // 3600)}h window: {concurrent}",
            )
        )
        recs.append(
            "Stagger these deployments; overlapping changes make root cause "
            "un-attributable if an incident follows."
        )

    # Factor 6: blast radius as a fraction of the fleet.
    radius = cascading_blast_radius(graph, deploy_id=deploy_id)
    affected = len(radius.robots)
    total = fleet_size if fleet_size is not None else len(graph.nodes(Label.ROBOT))
    if total and affected / total > 0.5:
        factors.append(
            RiskFactor(
                "wide_blast_radius",
                0.15,
                f"{affected}/{total} robots reachable, including "
                f"{len(radius.dependent_services)} downstream service(s)",
            )
        )
        recs.append("Roll out progressively (canary -> 10% -> 50%) to cap exposure.")

    score = min(1.0, sum(f.weight for f in factors))
    return RiskAssessment(
        deploy_id=deploy_id,
        score=score,
        level=_level(score),
        factors=factors,
        blast_radius=affected,
        recommendations=recs,
    )


def _family_incident_history(graph: KnowledgeGraph, family: str) -> List:
    """Incidents previously caused by any deployment of this model family."""
    out = []
    for model in graph.nodes(Label.MODEL):
        if model.get("model_name") != family:
            continue
        for _, dep in graph.neighbors(model.id, Rel.DEPLOYED_MODEL, "in"):
            for _, inc in graph.neighbors(dep.id, Rel.CAUSED_INCIDENT, "out"):
                out.append(inc)
    return out


def _concurrent_deployments(
    graph: KnowledgeGraph, dep, window: timedelta, now: Optional[datetime]
) -> List[str]:
    ts = dep.get("timestamp")
    if not isinstance(ts, datetime):
        return []
    out = []
    for other in graph.nodes(Label.DEPLOYMENT):
        if other.id == dep.id:
            continue
        ots = other.get("timestamp")
        if isinstance(ots, datetime) and abs((ots - ts).total_seconds()) <= window.total_seconds():
            out.append(other.id)
    return sorted(out)


@dataclass
class BlastRadius:
    """Everything a failure can reach, direct and transitive."""

    origin_services: Set[str] = field(default_factory=set)
    dependent_services: Set[str] = field(default_factory=set)
    robots: Set[str] = field(default_factory=set)
    # service_id -> hops from the origin (0 = the service that failed)
    depth: Dict[str, int] = field(default_factory=dict)

    @property
    def all_services(self) -> Set[str]:
        return self.origin_services | self.dependent_services


def cascading_blast_radius(
    graph: KnowledgeGraph,
    *,
    deploy_id: Optional[str] = None,
    service_id: Optional[str] = None,
    max_depth: int = 5,
) -> BlastRadius:
    """Propagate a failure through the service dependency chain.

    Starting from the service(s) a deployment touches, walk ``DEPENDS_ON``
    edges *inbound* — if X ``DEPENDS_ON`` Y and Y breaks, X breaks — and
    collect every robot running any reached service.

    Cycles are common in real dependency graphs (and are usually a bug worth
    surfacing); the traversal is visited-set guarded so they terminate.
    """
    radius = BlastRadius()

    origins: Set[str] = set()
    if service_id is not None:
        origins.add(service_id)
    if deploy_id is not None:
        for _, model in graph.neighbors(deploy_id, Rel.DEPLOYED_MODEL, "out"):
            for _, svc in graph.neighbors(model.id, Rel.RUNNING_ON, "out"):
                if svc.label == Label.SERVICE:
                    origins.add(svc.id)
    radius.origin_services = {s for s in origins if graph.has_node(s)}

    frontier = [(s, 0) for s in sorted(radius.origin_services)]
    seen: Set[str] = set(radius.origin_services)
    for s in radius.origin_services:
        radius.depth[s] = 0

    while frontier:
        svc, depth = frontier.pop(0)
        if depth >= max_depth:
            continue
        # Inbound DEPENDS_ON: services that require this one.
        for _, upstream in graph.neighbors(svc, Rel.DEPENDS_ON, "in"):
            if upstream.id in seen or upstream.label != Label.SERVICE:
                continue
            seen.add(upstream.id)
            radius.dependent_services.add(upstream.id)
            radius.depth[upstream.id] = depth + 1
            frontier.append((upstream.id, depth + 1))

    for svc in radius.all_services:
        for _, robot in graph.neighbors(svc, Rel.RUNS_SERVICE, "in"):
            if robot.label == Label.ROBOT:
                radius.robots.add(robot.id)
    return radius


def rank_deployment_risk(
    graph: KnowledgeGraph, *, now: Optional[datetime] = None, within_hours: float = 24.0
) -> List[RiskAssessment]:
    """Risk-rank recent deployments, most dangerous first."""
    deps = graph.recent_deployments(within_hours, now=now)
    out = [assess_deployment_risk(graph, d.id, now=now) for d in deps]
    return sorted(out, key=lambda a: (a.score, a.deploy_id), reverse=True)
