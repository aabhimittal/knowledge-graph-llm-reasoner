from datetime import datetime, timedelta

import pytest

from kgreasoner.graph import KnowledgeGraph
from kgreasoner.schema import Label, Rel


def build_small():
    g = KnowledgeGraph()
    g.add_node("R1", Label.ROBOT, fleet_id="f1")
    g.add_node("S1", Label.SERVICE, service_name="nav")
    g.add_node("M1", Label.MODEL, model_name="planner")
    g.add_node("D1", Label.DEPLOYMENT, timestamp=datetime(2025, 1, 1, 12))
    g.add_node("I1", Label.INCIDENT, type="idle_time_spike", start_time=datetime(2025, 1, 1, 13))
    g.add_edge("R1", Rel.RUNS_SERVICE, "S1")
    g.add_edge("M1", Rel.RUNNING_ON, "S1")
    g.add_edge("D1", Rel.DEPLOYED_MODEL, "M1")
    g.add_edge("I1", Rel.AFFECTED_ROBOTS, "R1")
    return g


def test_add_edge_unknown_node_raises():
    g = KnowledgeGraph()
    g.add_node("A", Label.ROBOT)
    with pytest.raises(KeyError):
        g.add_edge("A", Rel.RUNS_SERVICE, "missing")


def test_nodes_by_label():
    g = build_small()
    assert [n.id for n in g.nodes(Label.ROBOT)] == ["R1"]
    assert len(g.nodes()) == 5


def test_neighbors_direction_and_rel_filter():
    g = build_small()
    out = g.neighbors("R1", Rel.RUNS_SERVICE, "out")
    assert [n.id for _, n in out] == ["S1"]
    inc = g.neighbors("S1", Rel.RUNS_SERVICE, "in")
    assert [n.id for _, n in inc] == ["R1"]
    # rel filter excludes non-matching edges
    assert g.neighbors("R1", Rel.DEPLOYED_MODEL, "out") == []


def test_recent_deployments_window():
    g = KnowledgeGraph()
    now = datetime(2025, 1, 2, 0, 0)
    g.add_node("recent", Label.DEPLOYMENT, timestamp=now - timedelta(hours=1))
    g.add_node("old", Label.DEPLOYMENT, timestamp=now - timedelta(hours=48))
    ids = [d.id for d in g.recent_deployments(24, now=now)]
    assert ids == ["recent"]


def test_trace_incident_impact():
    g = build_small()
    result = g.trace_incident_impact("I1")
    assert [r.id for r in result["affected_robots"]] == ["R1"]
    assert [m.id for m in result["models"]] == ["M1"]
    assert [d.id for d in result["deployments"]] == ["D1"]


def test_neighborhood_reaches_multiple_hops():
    g = build_small()
    paths = g.neighborhood("I1", max_hops=3)
    # From the incident we should be able to reach the deployment within 3 hops:
    # I1 -> R1 -> S1 -> M1 (and M1 <- D1 is 4 hops, out of range)
    reached = {edge.dst for path in paths for edge in path} | {
        edge.src for path in paths for edge in path
    }
    assert {"I1", "R1", "S1", "M1"} <= reached


def test_metric_series_sorted():
    g = KnowledgeGraph()
    g.add_metric("E", "m", datetime(2025, 1, 1, 1), 2.0)
    g.add_metric("E", "m", datetime(2025, 1, 1, 0), 1.0)
    assert g.metric_values("E", "m") == [1.0, 2.0]
