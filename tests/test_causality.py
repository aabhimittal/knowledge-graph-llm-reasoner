"""Attribution guards: the ways a change-attribution system lies confidently.

The dangerous failures are not missed signals, they are over-confident ones —
blaming one of two simultaneous deployments, or a change that landed *after*
the metric had already degraded. Each test here pins a guard that downgrades
the verdict instead of publishing a wrong root cause.
"""

from datetime import datetime, timedelta

from kgreasoner import causality
from kgreasoner.causality import Verdict

T0 = datetime(2025, 6, 1, 12, 0, 0)


def step(n, at, low=0.0, high=1.0, step_min=1, start=T0):
    return [
        (start + timedelta(minutes=i * step_min), low if i < at else high)
        for i in range(n)
    ]


def flat(n, value=1.0, step_min=1):
    return [(T0 + timedelta(minutes=i * step_min), value) for i in range(n)]


# --- the clean case (control) ---------------------------------------------


def test_clean_causal_signal_is_attributed():
    cause = step(60, 20)
    effect = step(60, 25, low=5.0, high=25.0)
    ev = causality.assess("D1", cause, effect, cause_time=T0 + timedelta(minutes=20))
    assert ev.likely_causal
    assert ev.disqualifiers == []
    assert ev.correlation > 0.7
    assert causality.rank([ev]).verdict is Verdict.ATTRIBUTED


# --- confounded change window ---------------------------------------------


def test_simultaneous_deployments_are_confounded_not_attributed():
    """Two changes ship together; both correlate. Blaming one is a coin flip.

    This is the single most consequential guard: an automated rollback of the
    wrong service during an outage makes things worse.
    """
    effect = step(60, 25, low=5.0, high=25.0)
    a = causality.assess("DEPLOY-A", step(60, 20), effect)
    b = causality.assess("DEPLOY-B", step(60, 20), effect)
    attribution = causality.rank([a, b])
    assert attribution.verdict is Verdict.CONFOUNDED
    assert not attribution.is_actionable
    assert {r.candidate_id for r in attribution.rivals} == {"DEPLOY-B"}
    assert "stagger" in attribution.reason.lower()


def test_clearly_separated_candidates_are_attributed():
    """A weak rival must not trigger the confounded verdict."""
    effect = step(60, 25, low=5.0, high=25.0)
    strong = causality.assess("DEPLOY-A", step(60, 20), effect)
    weak = causality.assess("DEPLOY-B", flat(60), effect)  # flatlined, disqualified
    attribution = causality.rank([strong, weak])
    assert attribution.verdict is Verdict.ATTRIBUTED
    assert attribution.leader.candidate_id == "DEPLOY-A"


# --- anti-causal ordering --------------------------------------------------


def test_effect_preceding_cause_is_disqualified():
    """The metric was already degraded before the deployment landed."""
    effect = step(80, 25, low=5.0, high=25.0)  # degrades at T+25min
    cause = step(80, 60)  # deployment lands at T+60min
    ev = causality.assess(
        "DEPLOY-LATE", cause, effect, cause_time=T0 + timedelta(minutes=60)
    )
    assert "effect_precedes_cause" in ev.disqualifiers
    assert not ev.likely_causal
    assert causality.rank([ev]).verdict is Verdict.UNATTRIBUTED


def test_effect_after_cause_is_not_disqualified_for_ordering():
    ev = causality.assess(
        "DEPLOY-OK",
        step(60, 20),
        step(60, 25, low=5.0, high=25.0),
        cause_time=T0 + timedelta(minutes=20),
    )
    assert "effect_precedes_cause" not in ev.disqualifiers


# --- data-quality guards ---------------------------------------------------


def test_flatlined_cause_cannot_be_causal():
    """A stuck rollout signal correlates with nothing; zero variance."""
    ev = causality.assess("D1", flat(60), step(60, 25, low=5.0, high=25.0))
    assert "flatline_cause" in ev.disqualifiers
    assert not ev.likely_causal


def test_too_few_samples_yields_insufficient_data_verdict():
    ev = causality.assess("D1", step(4, 2), step(4, 2, low=5.0, high=25.0))
    assert "insufficient_overlap" in ev.disqualifiers
    assert causality.rank([ev]).verdict is Verdict.INSUFFICIENT_DATA


def test_sparse_telemetry_is_flagged():
    """Samples every 5 min against a 1-min expected cadence: 20% coverage."""
    cause = step(12, 4, step_min=5)
    effect = step(12, 6, low=5.0, high=25.0, step_min=5)
    ev = causality.assess("D1", cause, effect, expected_interval=timedelta(minutes=1))
    assert ev.overlap >= causality.MIN_OVERLAP
    assert ev.coverage < causality.MIN_COVERAGE
    assert "sparse_telemetry" in ev.disqualifiers
    assert not ev.likely_causal


def test_missing_series_is_disqualified_not_crashed():
    ev = causality.assess("D1", [], step(60, 25))
    assert "no_data" in ev.disqualifiers
    assert ev.overlap == 0


def test_series_with_no_temporal_overlap_is_disqualified():
    """Deployment telemetry from a different day than the incident."""
    ev = causality.assess(
        "D1", step(60, 20, start=T0 + timedelta(days=3)), step(60, 25, low=5.0, high=25.0)
    )
    assert "insufficient_overlap" in ev.disqualifiers


# --- ranking invariants ----------------------------------------------------


def test_disqualified_candidate_never_outranks_a_valid_one():
    """Score must gate on validity, not raw correlation."""
    effect = step(60, 25, low=5.0, high=25.0)
    valid = causality.assess("VALID", step(60, 20), effect)
    # Same perfect signal, but disqualified after the fact.
    bogus = causality.assess("BOGUS", step(60, 20), effect)
    bogus.disqualifiers.append("sparse_telemetry")
    bogus.correlation = 0.99
    attribution = causality.rank([valid, bogus])
    assert attribution.leader.candidate_id == "VALID"
    assert bogus.score == 0.0


def test_no_candidates_is_unattributed():
    assert causality.rank([]).verdict is Verdict.UNATTRIBUTED


def test_ranking_is_deterministic_on_ties():
    """Identical evidence must not reorder between runs (id is the tiebreak)."""
    effect = step(60, 25, low=5.0, high=25.0)
    evs = [causality.assess(cid, step(60, 20), effect) for cid in ("B", "A", "C")]
    first = [e.candidate_id for e in causality.rank(evs).ranked]
    second = [e.candidate_id for e in causality.rank(list(reversed(evs))).ranked]
    assert first == second
