"""Synthetic operational data reproducing the design document's scenario.

Builds a knowledge graph + RAG memory describing the "warehouse robots
experiencing more idle time" incident and its root cause (a task-planner model
deployment), plus an unrelated deployment as a distractor and a historical
post-mortem for the RAG layer to retrieve.

Running :func:`build_world` gives a fully populated :class:`OpsContext` that the
agent can diagnose end-to-end with no external services.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import List, Tuple

from .graph import KnowledgeGraph
from .memory import OperationalMemory
from .schema import Label, Rel
from .tools import OpsContext

# A fixed "now" so the demo is deterministic and reproducible.
NOW = datetime(2025, 12, 31, 12, 0, 0)


def _series(
    start: datetime,
    n: int,
    step_minutes: int,
    fn,
) -> List[Tuple[datetime, float]]:
    return [(start + timedelta(minutes=i * step_minutes), fn(i)) for i in range(n)]


def build_world(seed: int = 7) -> OpsContext:
    """Construct the populated graph + memory for the warehouse scenario."""
    g = KnowledgeGraph()

    # --- Fleet: 127 warehouse-east robots running a navigation service. ------
    robot_ids = [f"ROBOT-{i:04d}" for i in range(127)]
    for rid in robot_ids:
        g.add_node(rid, Label.ROBOT, fleet_id="warehouse-east", hardware_version="v2")

    g.add_node(
        "SVC-navigation",
        Label.SERVICE,
        service_name="navigation",
        namespace="fleet",
        replica_count=12,
        health_status="degraded",
    )
    for rid in robot_ids:
        g.add_edge(rid, Rel.RUNS_SERVICE, "SVC-navigation", error_rate=0.02)

    # A dependency chain so cascading blast radius has something to propagate
    # through: charging and picking both need navigation to function.
    for svc, robots in (("SVC-charging", robot_ids[:60]), ("SVC-picking", robot_ids[40:])):
        g.add_node(svc, Label.SERVICE, service_name=svc.split("-")[1], namespace="fleet")
        g.add_edge(svc, Rel.DEPENDS_ON, "SVC-navigation")
        for rid in robots:
            g.add_edge(rid, Rel.RUNS_SERVICE, svc, error_rate=0.01)

    # --- Models + deployments -----------------------------------------------
    # The culprit: task_planner_v3.1, deployed ~2h before the incident.
    g.add_node(
        "MODEL-task_planner_v3.1",
        Label.MODEL,
        model_name="task_planner",
        version="3.1",
        framework="TensorRT",
    )
    g.add_edge("MODEL-task_planner_v3.1", Rel.RUNNING_ON, "SVC-navigation")

    deploy_ts = NOW - timedelta(hours=2)
    g.add_node(
        "DEPLOY-9042",
        Label.DEPLOYMENT,
        model_id="MODEL-task_planner_v3.1",
        model_name="task_planner_v3.1",
        timestamp=deploy_ts,
        rollback_available=True,
        deployed_by="ci-bot",
    )
    g.add_edge("DEPLOY-9042", Rel.DEPLOYED_MODEL, "MODEL-task_planner_v3.1", rollout_percentage=100.0)

    # A distractor: an unrelated logging model deployed in the same window.
    g.add_node(
        "MODEL-logging_v1.4",
        Label.MODEL,
        model_name="logging",
        version="1.4",
        framework="ONNX",
    )
    g.add_node(
        "DEPLOY-9043",
        Label.DEPLOYMENT,
        model_id="MODEL-logging_v1.4",
        model_name="logging_v1.4",
        timestamp=NOW - timedelta(hours=5),
        rollback_available=True,
        deployed_by="ci-bot",
    )
    g.add_edge("DEPLOY-9043", Rel.DEPLOYED_MODEL, "MODEL-logging_v1.4", rollout_percentage=100.0)

    # --- Incident ------------------------------------------------------------
    incident_start = deploy_ts + timedelta(minutes=12)  # spike lags deploy by 12 min
    g.add_node(
        "INC-4729",
        Label.INCIDENT,
        type="idle_time_spike",
        severity="P1",
        start_time=incident_start,
        resolution_time=None,
        root_cause=None,
        duration_minutes=88,
    )
    # Affect the first 47 robots (matches the worked example's "47 robots").
    for rid in robot_ids[:47]:
        g.add_edge("INC-4729", Rel.AFFECTED_ROBOTS, rid, impact_percentage=19.8)
        g.add_edge(rid, Rel.EXPERIENCED_INCIDENT, "INC-4729")

    # --- Time-series metrics -------------------------------------------------
    # Common minute-resolution timeline covering the deployment + incident.
    span_start = NOW - timedelta(hours=3)
    n = 180  # 3 hours at 1-minute resolution
    deploy_tick = int((deploy_ts - span_start).total_seconds() // 60)

    # Deployment rollout: 0 before it ships, 1 after (a step function).
    g.add_metric_series(
        "DEPLOY-9042",
        "rollout",
        _series(span_start, n, 1, lambda i: 1.0 if i >= deploy_tick else 0.0),
    )
    # Logging deploy rolled out earlier (well before the span) -> constant 1,
    # which has zero variance and therefore cannot correlate with the spike.
    g.add_metric_series(
        "DEPLOY-9043",
        "rollout",
        _series(span_start, n, 1, lambda i: 1.0),
    )

    # Idle time: ~5% baseline, jumping to ~25% shortly after the deploy.
    def idle(i: int) -> float:
        base = 5.0 + 0.6 * math.sin(i / 9.0)  # gentle baseline wobble
        if i >= deploy_tick + 12:  # effect lags cause by ~12 minutes
            return base + 20.0 + 0.4 * math.sin(i / 5.0)
        return base

    g.add_metric_series("INC-4729", "idle_time_percentage", _series(span_start, n, 1, idle))

    # --- Historical record: the same model family broke the fleet before -----
    # This is what makes the pre-flight risk score predictive rather than
    # retrospective: task_planner has a P1 on its record.
    g.add_node(
        "MODEL-task_planner_v3.0",
        Label.MODEL,
        model_name="task_planner",
        version="3.0",
        framework="TensorRT",
    )
    g.add_node(
        "DEPLOY-8100",
        Label.DEPLOYMENT,
        model_id="MODEL-task_planner_v3.0",
        model_name="task_planner_v3.0",
        timestamp=NOW - timedelta(days=46),
        rollback_available=True,
        deployed_by="ci-bot",
    )
    g.add_node(
        "INC-3421",
        Label.INCIDENT,
        type="idle_time_spike",
        severity="P1",
        start_time=NOW - timedelta(days=46),
        resolution_time=NOW - timedelta(days=46) + timedelta(hours=3),
        root_cause="path planning timeout raised to 500ms",
        duration_minutes=180,
    )
    g.add_edge("DEPLOY-8100", Rel.DEPLOYED_MODEL, "MODEL-task_planner_v3.0")
    g.add_edge("DEPLOY-8100", Rel.CAUSED_INCIDENT, "INC-3421", confidence_score=0.93)

    # --- A pending, unvalidated pre-release deployment (risk demo) -----------
    g.add_node(
        "MODEL-task_planner_v4.0",
        Label.MODEL,
        model_name="task_planner",
        version="4.0-beta",
        framework="TensorRT",
    )
    g.add_node(
        "DEPLOY-9100",
        Label.DEPLOYMENT,
        model_id="MODEL-task_planner_v4.0",
        model_name="task_planner_v4.0-beta",
        timestamp=NOW - timedelta(minutes=30),
        rollback_available=False,
        deployed_by="engineer@example.com",
    )
    g.add_edge("DEPLOY-9100", Rel.DEPLOYED_MODEL, "MODEL-task_planner_v4.0")
    g.add_edge("MODEL-task_planner_v4.0", Rel.RUNNING_ON, "SVC-navigation")

    # The culprit deployment *was* canary-tested (it just wasn't enough).
    g.add_node("CANARY-01", Label.CANARY_ROBOT, fleet_id="warehouse-east")
    g.add_edge("DEPLOY-9042", Rel.TESTED_ON, "CANARY-01")

    # --- RAG memory: post-mortems / runbooks --------------------------------
    mem = OperationalMemory()
    mem.ingest(
        "PM-INC-3421",
        "Post-mortem INC-3421 (2024-11-15): task_planner_v3.0 deployment caused "
        "robot idle time to spike across the warehouse fleet. Root cause was an "
        "increased path-planning timeout. Resolution: rolled back the model and "
        "adjusted the planning timeout from 200ms to 500ms.",
        incident_id="INC-3421",
        model_family="task_planner",
        severity="P1",
        resolution="lower the path-planning timeout and roll back the task_planner model",
    )
    mem.ingest(
        "PM-INC-2980",
        "Post-mortem INC-2980 (2024-09-02): navigation service degradation after "
        "a battery firmware update. Robots idled waiting for recharge. Resolution: "
        "reverted the firmware and staggered charging schedules.",
        incident_id="INC-2980",
        model_family="firmware",
        severity="P2",
        resolution="revert the battery firmware update",
    )
    mem.ingest(
        "RUNBOOK-idle-time",
        "Runbook: robot idle time spikes. Check for recent task_planner or "
        "navigation model deployments in the last few hours, correlate the "
        "deployment timestamp with the idle-time metric, and roll back if the "
        "correlation is strong.",
        kind="runbook",
    )

    return OpsContext(graph=g, memory=mem, now=NOW)
