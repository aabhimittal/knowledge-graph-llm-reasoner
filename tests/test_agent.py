from kgreasoner import GraphReasoningAgent, build_world
from kgreasoner.tools import OpsContext


def test_world_builds():
    ctx = build_world()
    assert isinstance(ctx, OpsContext)
    # 127 robots + services + models + deployments + incident
    from kgreasoner.schema import Label

    assert len(ctx.graph.nodes(Label.ROBOT)) == 127
    assert len(ctx.memory) == 3


def test_tools_find_recent_deployments():
    ctx = build_world()
    deps = ctx.find_recent_deployments(24)
    ids = {d["deploy_id"] for d in deps}
    assert "DEPLOY-9042" in ids
    assert "DEPLOY-9043" in ids


def test_correlation_identifies_culprit_over_distractor():
    ctx = build_world()
    culprit = ctx.calculate_correlation("DEPLOY-9042", "INC-4729")
    distractor = ctx.calculate_correlation("DEPLOY-9043", "INC-4729")
    assert culprit["correlation"] > 0.7
    assert culprit["likely_causal"] is True
    # The distractor rolled out earlier with no variance -> not causal.
    assert distractor["likely_causal"] is False
    assert culprit["correlation"] > distractor["correlation"]


def test_retrieve_similar_incidents_finds_postmortem():
    ctx = build_world()
    hits = ctx.retrieve_similar_incidents(
        "task planner deployment caused robot idle time spike", limit=1
    )
    assert hits[0]["doc_id"] == "PM-INC-3421"


def test_agent_diagnoses_root_cause():
    ctx = build_world()
    agent = GraphReasoningAgent(ctx)
    result = agent.diagnose_idle_time(
        "Why are warehouse robots experiencing more idle time since yesterday?"
    )
    assert result.root_cause is not None
    assert result.root_cause["deploy_id"] == "DEPLOY-9042"
    assert result.root_cause["incident_id"] == "INC-4729"
    assert result.confidence > 0.7
    # Impact should match the seeded blast radius.
    assert result.root_cause["affected_robot_count"] == 47
    # A rollback recommendation must be present.
    assert any("roll back" in a.lower() for a in result.recommended_actions)
    # The deterministic answer mentions the culprit deployment.
    assert "DEPLOY-9042" in result.answer


def test_agent_trace_is_populated():
    ctx = build_world()
    agent = GraphReasoningAgent(ctx)
    result = agent.diagnose_idle_time("idle time")
    assert len(result.steps) >= 5
    trace = result.format_trace()
    assert "Thought 1:" in trace


def test_custom_synthesizer_is_used():
    ctx = build_world()
    agent = GraphReasoningAgent(ctx, synthesizer=lambda r, c: "SYNTH-OK")
    result = agent.diagnose_idle_time("idle time")
    assert result.answer == "SYNTH-OK"
