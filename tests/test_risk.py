"""Pre-flight risk scoring and cascading blast radius.

Industrial edge cases covered: dependency cycles (which hang naive traversal),
orphan deployments, diamond dependencies (double-counting), self-dependency,
and fleets large enough that an accidental O(n^2) walk would be noticed.
"""

from datetime import datetime, timedelta

import pytest

from kgreasoner import build_world, risk
from kgreasoner.graph import KnowledgeGraph
from kgreasoner.schema import Label, Rel

NOW = datetime(2025, 12, 31, 12, 0, 0)


def _chain():
    """A -> B -> C dependency chain (A depends on B depends on C)."""
    g = KnowledgeGraph()
    for svc in ("SVC-A", "SVC-B", "SVC-C"):
        g.add_node(svc, Label.SERVICE, service_name=svc)
    g.add_edge("SVC-A", Rel.DEPENDS_ON, "SVC-B")
    g.add_edge("SVC-B", Rel.DEPENDS_ON, "SVC-C")
    for i, svc in enumerate(("SVC-A", "SVC-B", "SVC-C")):
        rid = f"R{i}"
        g.add_node(rid, Label.ROBOT)
        g.add_edge(rid, Rel.RUNS_SERVICE, svc)
    return g


# --- cascading blast radius ------------------------------------------------


def test_cascade_propagates_transitively_upstream():
    """C fails -> B (depends on C) fails -> A (depends on B) fails."""
    g = _chain()
    radius = risk.cascading_blast_radius(g, service_id="SVC-C")
    assert radius.origin_services == {"SVC-C"}
    assert radius.dependent_services == {"SVC-A", "SVC-B"}
    assert radius.robots == {"R0", "R1", "R2"}
    assert radius.depth == {"SVC-C": 0, "SVC-B": 1, "SVC-A": 2}


def test_cascade_does_not_propagate_downstream():
    """A failing does not break the services it depends on."""
    radius = risk.cascading_blast_radius(_chain(), service_id="SVC-A")
    assert radius.dependent_services == set()
    assert radius.robots == {"R0"}


def test_cascade_terminates_on_dependency_cycle():
    """Circular dependencies exist in real systems and must not hang."""
    g = KnowledgeGraph()
    for svc in ("SVC-X", "SVC-Y"):
        g.add_node(svc, Label.SERVICE)
    g.add_edge("SVC-X", Rel.DEPENDS_ON, "SVC-Y")
    g.add_edge("SVC-Y", Rel.DEPENDS_ON, "SVC-X")
    radius = risk.cascading_blast_radius(g, service_id="SVC-X")
    assert radius.all_services == {"SVC-X", "SVC-Y"}


def test_cascade_handles_self_dependency():
    g = KnowledgeGraph()
    g.add_node("SVC-S", Label.SERVICE)
    g.add_edge("SVC-S", Rel.DEPENDS_ON, "SVC-S")
    assert risk.cascading_blast_radius(g, service_id="SVC-S").all_services == {"SVC-S"}


def test_cascade_does_not_double_count_diamond_dependencies():
    """A depends on B and C; both depend on D. Robots counted once."""
    g = KnowledgeGraph()
    for svc in ("A", "B", "C", "D"):
        g.add_node(f"SVC-{svc}", Label.SERVICE)
    g.add_edge("SVC-A", Rel.DEPENDS_ON, "SVC-B")
    g.add_edge("SVC-A", Rel.DEPENDS_ON, "SVC-C")
    g.add_edge("SVC-B", Rel.DEPENDS_ON, "SVC-D")
    g.add_edge("SVC-C", Rel.DEPENDS_ON, "SVC-D")
    g.add_node("R", Label.ROBOT)
    for svc in ("A", "B", "C", "D"):
        g.add_edge("R", Rel.RUNS_SERVICE, f"SVC-{svc}")
    radius = risk.cascading_blast_radius(g, service_id="SVC-D")
    assert radius.robots == {"R"}
    assert radius.dependent_services == {"SVC-A", "SVC-B", "SVC-C"}


def test_cascade_respects_max_depth():
    radius = risk.cascading_blast_radius(_chain(), service_id="SVC-C", max_depth=1)
    assert radius.dependent_services == {"SVC-B"}


def test_cascade_on_unknown_service_is_empty_not_error():
    assert risk.cascading_blast_radius(_chain(), service_id="SVC-MISSING").robots == set()


def test_cascade_scales_to_a_large_fleet():
    """2k robots across a 3-deep chain must complete promptly."""
    g = _chain()
    for i in range(2000):
        rid = f"BIG-{i}"
        g.add_node(rid, Label.ROBOT)
        g.add_edge(rid, Rel.RUNS_SERVICE, "SVC-A")
    radius = risk.cascading_blast_radius(g, service_id="SVC-C")
    assert len(radius.robots) == 2003


# --- deployment risk scoring ----------------------------------------------


def test_unvalidated_prerelease_with_bad_history_is_critical():
    """DEPLOY-9100: no canary, 4.0-beta, family caused a P1, no rollback."""
    ctx = build_world()
    assessment = ctx.assess_deployment_risk("DEPLOY-9100")
    names = {f.name for f in assessment.factors}
    assert {"no_canary", "prerelease_version", "family_incident_history", "no_rollback"} <= names
    assert assessment.level == "CRITICAL"
    assert assessment.score >= 0.7
    assert any("canary" in r.lower() for r in assessment.recommendations)


def test_canary_tested_deployment_does_not_get_the_canary_penalty():
    ctx = build_world()
    assessment = ctx.assess_deployment_risk("DEPLOY-9042")
    assert "no_canary" not in {f.name for f in assessment.factors}


def test_risk_ranking_puts_the_riskiest_first():
    ctx = build_world()
    ranked = ctx.rank_deployment_risk(within_hours=24)
    assert ranked[0].deploy_id == "DEPLOY-9100"
    assert all(
        ranked[i].score >= ranked[i + 1].score for i in range(len(ranked) - 1)
    )


def test_isolated_deployment_scores_low_with_no_factors():
    """A deployment wired to nothing must not accrue phantom risk."""
    g = KnowledgeGraph()
    g.add_node("D-ISO", Label.DEPLOYMENT, timestamp=NOW, rollback_available=True)
    g.add_node("CAN-1", Label.CANARY_ROBOT)
    g.add_edge("D-ISO", Rel.TESTED_ON, "CAN-1")
    assessment = risk.assess_deployment_risk(g, "D-ISO", now=NOW)
    assert assessment.factors == []
    assert assessment.level == "LOW"
    assert assessment.blast_radius == 0


def test_deployment_without_timestamp_does_not_crash_concurrency_check():
    """Backfilled records routinely lack timestamps."""
    g = KnowledgeGraph()
    g.add_node("D-NOTS", Label.DEPLOYMENT, rollback_available=True)
    g.add_node("CAN", Label.CANARY_ROBOT)
    g.add_edge("D-NOTS", Rel.TESTED_ON, "CAN")
    assessment = risk.assess_deployment_risk(g, "D-NOTS", now=NOW)
    assert "concurrent_changes" not in {f.name for f in assessment.factors}


def test_concurrent_changes_factor_fires_in_a_busy_window():
    g = KnowledgeGraph()
    g.add_node("CAN", Label.CANARY_ROBOT)
    for i in range(4):
        did = f"D{i}"
        g.add_node(did, Label.DEPLOYMENT, timestamp=NOW - timedelta(minutes=i * 10),
                   rollback_available=True)
        g.add_edge(did, Rel.TESTED_ON, "CAN")
    assessment = risk.assess_deployment_risk(g, "D0", now=NOW)
    factor = next(f for f in assessment.factors if f.name == "concurrent_changes")
    assert "3 other deployment(s)" in factor.detail
    assert any("stagger" in r.lower() for r in assessment.recommendations)


def test_risk_explain_is_human_readable():
    ctx = build_world()
    text = ctx.assess_deployment_risk("DEPLOY-9100").explain()
    assert "CRITICAL" in text and "no_canary" in text


def test_unknown_deployment_raises():
    with pytest.raises(KeyError):
        risk.assess_deployment_risk(KnowledgeGraph(), "nope")
