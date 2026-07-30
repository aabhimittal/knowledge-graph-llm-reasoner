"""End-to-end scenarios a fleet actually produces, driven through the agent.

These assert on *operator-visible behaviour*: what the agent recommends, and
whether it admits uncertainty. A reasoner that recommends rolling back the
wrong service during an outage is worse than one that says "escalate".
"""

from datetime import datetime, timedelta

from kgreasoner import GraphReasoningAgent, build_world
from kgreasoner.graph import KnowledgeGraph
from kgreasoner.memory import OperationalMemory
from kgreasoner.schema import Label, Rel
from kgreasoner.tools import OpsContext

NOW = datetime(2025, 12, 31, 12, 0, 0)


def _world(
    n_deployments=1,
    deploy_offset_min=120,
    effect_onset_min=None,
    n_robots=6,
    with_metrics=True,
    n_samples=180,
):
    """Minimal fleet: N deployments in one window plus one idle-time incident."""
    g = KnowledgeGraph()
    span_start = NOW - timedelta(hours=3)
    deploy_ts = NOW - timedelta(minutes=deploy_offset_min)
    deploy_tick = int((deploy_ts - span_start).total_seconds() // 60)
    onset_tick = deploy_tick + 12 if effect_onset_min is None else effect_onset_min

    g.add_node("SVC", Label.SERVICE, service_name="nav")
    robots = [f"R{i}" for i in range(n_robots)]
    for rid in robots:
        g.add_node(rid, Label.ROBOT, fleet_id="test")
        g.add_edge(rid, Rel.RUNS_SERVICE, "SVC", error_rate=0.02)

    g.add_node(
        "INC-1",
        Label.INCIDENT,
        type="idle_time_spike",
        severity="P1",
        start_time=span_start + timedelta(minutes=onset_tick),
        duration_minutes=60,
    )
    for rid in robots:
        g.add_edge("INC-1", Rel.AFFECTED_ROBOTS, rid, impact_percentage=20.0)

    for d in range(n_deployments):
        did, mid = f"DEPLOY-{d}", f"MODEL-{d}"
        g.add_node(mid, Label.MODEL, model_name=f"planner_{d}", version="1.0")
        g.add_edge(mid, Rel.RUNNING_ON, "SVC")
        g.add_node(
            did,
            Label.DEPLOYMENT,
            model_id=mid,
            model_name=f"planner_{d}_v1.0",
            timestamp=deploy_ts,
            rollback_available=True,
        )
        g.add_edge(did, Rel.DEPLOYED_MODEL, mid)
        if with_metrics:
            g.add_metric_series(
                did,
                "rollout",
                [
                    (span_start + timedelta(minutes=i), 1.0 if i >= deploy_tick else 0.0)
                    for i in range(n_samples)
                ],
            )

    if with_metrics:
        g.add_metric_series(
            "INC-1",
            "idle_time_percentage",
            [
                (span_start + timedelta(minutes=i), 25.0 if i >= onset_tick else 5.0)
                for i in range(n_samples)
            ],
        )

    mem = OperationalMemory()
    mem.ingest(
        "PM-OLD",
        "Post-mortem: planner deployment caused robot idle time spike; "
        "resolution was rolling back the planner model.",
        resolution="roll back the planner model",
    )
    return OpsContext(graph=g, memory=mem, now=NOW)


# --- the control case ------------------------------------------------------


def test_single_deployment_is_attributed_and_actionable():
    result = GraphReasoningAgent(_world(1)).diagnose_idle_time("idle time up")
    assert result.verdict == "attributed"
    assert result.is_actionable
    assert result.root_cause["deploy_id"] == "DEPLOY-0"
    assert any("roll back" in a.lower() for a in result.recommended_actions)


# --- confounded change window (the money case) ----------------------------


def test_confounded_window_refuses_to_recommend_a_rollback():
    """Two deployments shipped together: naming a culprit would be a guess."""
    result = GraphReasoningAgent(_world(2)).diagnose_idle_time("idle time up")
    assert result.verdict == "confounded"
    assert not result.is_actionable
    assert result.rival_hypotheses
    joined = " ".join(result.recommended_actions).lower()
    assert "do not auto-roll-back" in joined
    assert "escalate" in joined or "bisect" in joined
    # No action may tell the operator to roll back a specific deployment.
    assert not any(a.lower().startswith("immediate: roll back") for a in result.recommended_actions)


def test_confounded_verdict_caps_confidence():
    """Strong correlation must not read as high confidence in one candidate."""
    confounded = GraphReasoningAgent(_world(2)).diagnose_idle_time("idle")
    clean = GraphReasoningAgent(_world(1)).diagnose_idle_time("idle")
    assert confounded.confidence <= 0.5
    assert clean.confidence > confounded.confidence


def test_confounded_answer_states_the_rivals():
    result = GraphReasoningAgent(_world(3)).diagnose_idle_time("idle")
    assert "CONFOUNDED" in result.answer
    for rival in result.rival_hypotheses:
        assert rival in result.answer


# --- anti-causal ordering --------------------------------------------------


def test_deployment_after_the_degradation_is_not_blamed():
    """Metric degraded at T+20; deployment landed at T+150. Not the cause."""
    ctx = _world(1, deploy_offset_min=30, effect_onset_min=20)
    result = GraphReasoningAgent(ctx).diagnose_idle_time("idle time up")
    assert result.verdict in ("unattributed", "insufficient_data")
    assert not result.is_actionable
    assert result.root_cause is None
    assert "unable to attribute" in result.answer.lower()


# --- degraded / missing data ----------------------------------------------


def test_incident_without_telemetry_yields_insufficient_data():
    ctx = _world(1, with_metrics=False)
    result = GraphReasoningAgent(ctx).diagnose_idle_time("idle time up")
    assert result.verdict == "insufficient_data"
    assert not result.is_actionable
    assert result.root_cause is None


def test_short_telemetry_window_does_not_produce_a_confident_verdict():
    ctx = _world(1, n_samples=5)
    result = GraphReasoningAgent(ctx).diagnose_idle_time("idle time up")
    assert not result.is_actionable


def test_no_incidents_reports_cleanly():
    g = KnowledgeGraph()
    g.add_node("R0", Label.ROBOT)
    ctx = OpsContext(graph=g, memory=OperationalMemory(), now=NOW)
    result = GraphReasoningAgent(ctx).diagnose_idle_time("idle time up")
    assert "No matching incidents" in result.answer
    assert result.root_cause is None


def test_empty_world_does_not_crash():
    ctx = OpsContext(graph=KnowledgeGraph(), memory=OperationalMemory(), now=NOW)
    result = GraphReasoningAgent(ctx).diagnose_idle_time("anything")
    assert result.root_cause is None


# --- historical noise ------------------------------------------------------


def test_months_old_incident_is_outside_the_window():
    """The seeded world carries a P1 from 46 days ago; a 7-day query must
    not drag it in as evidence about today."""
    ctx = build_world()
    result = GraphReasoningAgent(ctx).diagnose_idle_time("idle", time_window_hours=168)
    assert result.root_cause["incident_id"] == "INC-4729"
    assert "INC-3421" not in [s.observation for s in result.steps][0]


def test_widening_the_window_pulls_in_the_historical_incident():
    ctx = build_world()
    result = GraphReasoningAgent(ctx).diagnose_idle_time("idle", time_window_hours=24 * 90)
    traced = " ".join(s.action for s in result.steps)
    assert "INC-3421" in traced


# --- determinism / idempotency --------------------------------------------


def test_repeated_diagnosis_is_identical():
    """Same graph, same answer — an on-call engineer re-running must not get
    a different culprit."""
    a = GraphReasoningAgent(build_world()).diagnose_idle_time("idle")
    b = GraphReasoningAgent(build_world()).diagnose_idle_time("idle")
    assert (a.verdict, a.confidence, a.answer) == (b.verdict, b.confidence, b.answer)
    assert [s.action for s in a.steps] == [s.action for s in b.steps]


# --- scale -----------------------------------------------------------------

def test_large_fleet_diagnosis_completes():
    """1,200 robots on one incident: traversal must stay linear enough to run."""
    ctx = _world(1, n_robots=1200)
    result = GraphReasoningAgent(ctx).diagnose_idle_time("idle")
    assert result.root_cause["affected_robot_count"] == 1200
    assert result.is_actionable
