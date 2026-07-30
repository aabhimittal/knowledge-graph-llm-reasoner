"""Counterfactual simulation and multi-dimensional impact scoring.

Edge cases that matter when this number ends up in a postmortem or a budget
request: a "rollback" that is actually later than what happened must not
manufacture savings, mitigation latency must be honoured, and irregular
sampling must not distort the integral.
"""

from datetime import datetime, timedelta

from kgreasoner import build_world, counterfactual

T0 = datetime(2025, 6, 1, 12, 0, 0)
MITIGATED = T0 + timedelta(minutes=120)


def spike_series(step_min=1, n=180, onset_min=30, low=5.0, high=25.0):
    """Idle-time percentage: healthy, then degraded from ``onset_min``."""
    return [
        (T0 + timedelta(minutes=i * step_min), high if i * step_min >= onset_min else low)
        for i in range(n)
    ]


# --- directionality / clamping --------------------------------------------


def test_rollback_later_than_actual_prevents_nothing():
    """Must never report negative or fabricated savings."""
    cf = counterfactual.simulate_rollback(
        spike_series(),
        actual_mitigation=MITIGATED,
        hypothetical_mitigation=MITIGATED + timedelta(minutes=30),
        robots_affected=47,
    )
    assert cf.minutes_earlier == 0.0
    assert cf.idle_minutes_prevented == 0.0
    assert cf.cost_saved == 0.0
    assert any("not earlier" in n for n in cf.notes)


def test_identical_mitigation_time_prevents_nothing():
    cf = counterfactual.simulate_rollback(
        spike_series(),
        actual_mitigation=MITIGATED,
        hypothetical_mitigation=MITIGATED,
        robots_affected=47,
    )
    assert cf.idle_minutes_prevented == 0.0


def test_earlier_mitigation_prevents_proportional_impact():
    """Mitigating 60 min earlier removes ~60 min of the 90-min excess."""
    cf = counterfactual.simulate_rollback(
        spike_series(),
        actual_mitigation=MITIGATED,
        hypothetical_mitigation=MITIGATED - timedelta(minutes=60),
        robots_affected=10,
        mitigation_lag=timedelta(0),
    )
    # 20 percentage-points excess * 60 min / 100 * 10 robots = 120 robot-minutes
    assert cf.idle_minutes_prevented == 120.0
    assert cf.cost_saved == 120.0 * 0.75
    # Total excess spans minutes 30..179 (149 min); 60 of those are prevented.
    assert abs(cf.fraction_of_impact_prevented - 60 / 149) < 0.02


def test_mitigation_lag_reduces_the_benefit():
    """A rollback takes time to propagate; the head start shrinks by the lag."""
    kwargs = dict(
        actual_mitigation=MITIGATED,
        hypothetical_mitigation=MITIGATED - timedelta(minutes=30),
        robots_affected=10,
    )
    instant = counterfactual.simulate_rollback(
        spike_series(), mitigation_lag=timedelta(0), **kwargs
    )
    laggy = counterfactual.simulate_rollback(
        spike_series(), mitigation_lag=timedelta(minutes=20), **kwargs
    )
    assert laggy.idle_minutes_prevented < instant.idle_minutes_prevented
    assert laggy.idle_minutes_prevented > 0


def test_lag_exceeding_head_start_prevents_nothing_and_says_so():
    cf = counterfactual.simulate_rollback(
        spike_series(),
        actual_mitigation=MITIGATED,
        hypothetical_mitigation=MITIGATED - timedelta(minutes=5),
        robots_affected=10,
        mitigation_lag=timedelta(minutes=30),
    )
    assert cf.idle_minutes_prevented == 0.0
    assert any("lag" in n for n in cf.notes)


# --- integration correctness ----------------------------------------------


def test_irregular_sampling_yields_the_same_area_as_regular():
    """The integral is over real minutes, so cadence must not change it."""
    dense = spike_series(step_min=1, n=180)
    coarse = spike_series(step_min=5, n=36)
    kwargs = dict(
        actual_mitigation=MITIGATED,
        hypothetical_mitigation=MITIGATED - timedelta(minutes=60),
        robots_affected=10,
        mitigation_lag=timedelta(0),
    )
    a = counterfactual.simulate_rollback(dense, **kwargs)
    b = counterfactual.simulate_rollback(coarse, **kwargs)
    assert abs(a.idle_minutes_prevented - b.idle_minutes_prevented) < 1.0


def test_window_boundary_between_samples_is_interpolated():
    """A boundary mid-segment must not quantise to the nearest sample."""
    series = spike_series(step_min=10, n=18)
    cf = counterfactual.simulate_rollback(
        series,
        actual_mitigation=MITIGATED,
        hypothetical_mitigation=MITIGATED - timedelta(minutes=25),
        robots_affected=1,
        mitigation_lag=timedelta(0),
    )
    # 20 points excess * 25 min / 100 = 5.0 robot-idle-minutes
    assert abs(cf.idle_minutes_prevented - 5.0) < 0.2


def test_healthy_metric_has_no_excess_to_prevent():
    flat = [(T0 + timedelta(minutes=i), 5.0) for i in range(180)]
    cf = counterfactual.simulate_rollback(
        flat,
        actual_mitigation=MITIGATED,
        hypothetical_mitigation=MITIGATED - timedelta(minutes=60),
        robots_affected=10,
    )
    assert cf.idle_minutes_prevented == 0.0
    assert cf.fraction_of_impact_prevented == 0.0


# --- degenerate inputs -----------------------------------------------------


def test_no_telemetry_degrades_gracefully():
    cf = counterfactual.simulate_rollback(
        [],
        actual_mitigation=MITIGATED,
        hypothetical_mitigation=T0,
        robots_affected=47,
    )
    assert cf.idle_minutes_prevented == 0.0
    assert any("no telemetry" in n for n in cf.notes)


def test_zero_robots_affected_is_reported_not_divided_by():
    cf = counterfactual.simulate_rollback(
        spike_series(),
        actual_mitigation=MITIGATED,
        hypothetical_mitigation=MITIGATED - timedelta(minutes=60),
        robots_affected=0,
    )
    assert cf.idle_minutes_prevented == 0.0
    assert any("no robots" in n for n in cf.notes)


def test_negative_robot_count_is_clamped():
    cf = counterfactual.simulate_rollback(
        spike_series(),
        actual_mitigation=MITIGATED,
        hypothetical_mitigation=MITIGATED - timedelta(minutes=60),
        robots_affected=-5,
    )
    assert cf.robots_affected == 0
    assert cf.idle_minutes_prevented == 0.0


def test_summary_is_human_readable():
    cf = counterfactual.simulate_rollback(
        spike_series(),
        actual_mitigation=MITIGATED,
        hypothetical_mitigation=MITIGATED - timedelta(minutes=60),
        robots_affected=47,
        mitigation_lag=timedelta(0),
    )
    assert "earlier" in cf.summary() and "robot-idle-minutes" in cf.summary()


# --- multi-dimensional impact ---------------------------------------------


def test_missing_dimension_renormalizes_instead_of_under_reporting():
    """A dead business-metrics source must not silently halve severity."""
    only_reliability = counterfactual.analyze_impact({"reliability": 0.8})
    assert only_reliability.overall_score == 0.8  # not 0.8 * 0.40


def test_unknown_dimensions_are_weighted_equally():
    out = counterfactual.analyze_impact({"weird_metric": 0.6})
    assert out.overall_score == 0.6


def test_weighted_blend_of_all_dimensions():
    out = counterfactual.analyze_impact(
        {"performance": 1.0, "reliability": 0.0, "efficiency": 0.0, "business": 0.0}
    )
    assert abs(out.overall_score - 0.30) < 1e-6


def test_values_are_clamped_to_unit_range():
    out = counterfactual.analyze_impact({"reliability": 5.0, "efficiency": -2.0})
    assert out.breakdown["reliability"] == 1.0
    assert out.breakdown["efficiency"] == 0.0


def test_sla_breaches_escalate_severity():
    out = counterfactual.analyze_impact(
        {"reliability": 0.4, "efficiency": 0.3},
        sla_thresholds={"reliability": 0.25, "efficiency": 0.15},
    )
    assert len(out.sla_violations) == 2
    assert out.severity == "CRITICAL"


def test_empty_dimensions_is_none_severity():
    out = counterfactual.analyze_impact({})
    assert out.severity == "NONE" and out.overall_score == 0.0


# --- integration with the seeded world ------------------------------------


def test_seeded_incident_counterfactual_and_impact():
    ctx = build_world()
    cf = ctx.simulate_rollback("INC-4729", minutes_earlier=60)
    assert cf.idle_minutes_prevented > 0
    assert cf.robots_affected == 47
    impact = ctx.analyze_impact("INC-4729")
    assert impact.severity in ("HIGH", "CRITICAL")
    assert "reliability" in impact.breakdown
