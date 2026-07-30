"""Counterfactual reasoning and multi-dimensional impact scoring.

Two questions an operator asks after every incident:

1. *"What would it have cost us to catch this sooner?"* — the value of faster
   detection, quantified. :func:`simulate_rollback` integrates the excess of the
   affected metric over its own baseline between a hypothetical mitigation and
   the real one, converting "we were slow" into robot-minutes and currency.
   That number is what justifies investing in canary gates and alerting.

2. *"How bad was it, really?"* — a single metric flatters or exaggerates.
   :func:`analyze_impact` scores an incident across performance, reliability,
   efficiency and business dimensions and reports SLA breaches per dimension.

The integration is a trapezoid over *timestamped* samples, so irregular
sampling and gaps (an offline robot) are handled correctly — the area is
measured in real minutes, not sample counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

from . import timeseries
from .timeseries import Series

# Default weights for the composite impact score.
DEFAULT_WEIGHTS = {
    "performance": 0.30,
    "reliability": 0.40,
    "efficiency": 0.20,
    "business": 0.10,
}


@dataclass
class Counterfactual:
    """An alternative timeline and what it would have saved."""

    hypothetical_mitigation: datetime
    actual_mitigation: datetime
    minutes_earlier: float
    robots_affected: int
    excess_robot_minutes_prevented: float
    idle_minutes_prevented: float
    cost_saved: float
    fraction_of_impact_prevented: float
    notes: List[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"Mitigating {self.minutes_earlier:.0f} min earlier would have "
            f"prevented {self.idle_minutes_prevented:.0f} robot-idle-minutes "
            f"across {self.robots_affected} robot(s) "
            f"({self.fraction_of_impact_prevented * 100:.0f}% of total impact), "
            f"saving ~{self.cost_saved:.2f}."
        )


def _percentile(sorted_vals: List[float], q: float) -> float:
    """Linear-interpolated percentile of a pre-sorted list."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] * (1 - (pos - lo)) + sorted_vals[hi] * (pos - lo)


def _baseline(series: List[Tuple[datetime, float]], quantile: float = 0.10) -> float:
    """Estimate the healthy level as a low quantile of the whole window.

    A leading-window mean is the obvious choice and the wrong one: if the
    degradation starts early — or the fetched window happens to begin mid
    incident — the "baseline" absorbs degraded samples, shrinks the computed
    excess, and *understates* the impact. A low quantile is robust to where in
    the window the incident sits.

    Caveat: if an incident covers essentially the entire window, no healthy
    samples exist and the quantile lands on degraded data, again understating
    impact. Fetch a window with pre-incident headroom to avoid that.
    """
    if not series:
        return 0.0
    return _percentile(sorted(v for _, v in series), quantile)


def _excess_area(
    series: List[Tuple[datetime, float]],
    baseline: float,
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
) -> float:
    """Trapezoidal area of ``max(value - baseline, 0)`` in units*minutes.

    Restricted to ``[start, end]``. Samples are interpolated at the boundaries
    so a window edge falling between samples does not quantise the result.
    """
    if len(series) < 2:
        return 0.0
    lo = start or series[0][0]
    hi = end or series[-1][0]
    if hi <= lo:
        return 0.0

    total = 0.0
    for (t0, v0), (t1, v1) in zip(series, series[1:]):
        if t1 <= lo or t0 >= hi:
            continue
        # Clip the segment to the window, interpolating the values.
        span = (t1 - t0).total_seconds()
        if span <= 0:
            continue
        a_t, b_t = max(t0, lo), min(t1, hi)
        a_v = v0 + (v1 - v0) * ((a_t - t0).total_seconds() / span)
        b_v = v0 + (v1 - v0) * ((b_t - t0).total_seconds() / span)
        e0, e1 = max(a_v - baseline, 0.0), max(b_v - baseline, 0.0)
        minutes = (b_t - a_t).total_seconds() / 60.0
        total += 0.5 * (e0 + e1) * minutes
    return total


def simulate_rollback(
    metric_series: Series,
    *,
    actual_mitigation: datetime,
    hypothetical_mitigation: datetime,
    robots_affected: int,
    mitigation_lag: timedelta = timedelta(minutes=5),
    cost_per_robot_minute: float = 0.75,
    baseline_quantile: float = 0.10,
) -> Counterfactual:
    """Quantify the impact avoided by mitigating earlier.

    ``mitigation_lag`` models reality: a rollback is not instantaneous — it
    takes time to propagate across the fleet, so the counterfactual timeline
    only diverges after the lag. Rolling back *later* than what actually
    happened prevents nothing (the result is clamped at zero, never negative).
    """
    series = timeseries.clean(metric_series)
    notes: List[str] = []
    actual = timeseries._normalize_tz(actual_mitigation)
    hypo = timeseries._normalize_tz(hypothetical_mitigation)

    if not series:
        return Counterfactual(
            hypothetical_mitigation=hypo,
            actual_mitigation=actual,
            minutes_earlier=0.0,
            robots_affected=robots_affected,
            excess_robot_minutes_prevented=0.0,
            idle_minutes_prevented=0.0,
            cost_saved=0.0,
            fraction_of_impact_prevented=0.0,
            notes=["no telemetry available; counterfactual not computable"],
        )

    minutes_earlier = max(0.0, (actual - hypo).total_seconds() / 60.0)
    if minutes_earlier == 0.0:
        notes.append(
            "hypothetical mitigation is not earlier than the actual one; "
            "nothing would have been prevented"
        )

    baseline = _baseline(series, baseline_quantile)
    effective = hypo + mitigation_lag
    if effective >= actual:
        notes.append(
            f"mitigation lag ({mitigation_lag}) consumes the entire head start; "
            "no material impact avoided"
        )

    total_excess = _excess_area(series, baseline)
    prevented_excess = _excess_area(series, baseline, start=effective, end=actual)
    if robots_affected <= 0:
        notes.append("no robots recorded as affected; per-robot totals are zero")

    # The metric is a percentage of time idle, so excess-percent * minutes / 100
    # converts to idle-minutes per robot.
    idle_minutes = prevented_excess / 100.0 * max(robots_affected, 0)
    fraction = (prevented_excess / total_excess) if total_excess > 0 else 0.0

    return Counterfactual(
        hypothetical_mitigation=hypo,
        actual_mitigation=actual,
        minutes_earlier=minutes_earlier,
        robots_affected=max(robots_affected, 0),
        excess_robot_minutes_prevented=prevented_excess * max(robots_affected, 0),
        idle_minutes_prevented=idle_minutes,
        cost_saved=idle_minutes * cost_per_robot_minute,
        fraction_of_impact_prevented=max(0.0, min(1.0, fraction)),
        notes=notes,
    )


@dataclass
class ImpactAnalysis:
    """Weighted, multi-dimensional severity of an incident."""

    overall_score: float
    breakdown: Dict[str, float]
    sla_violations: List[str] = field(default_factory=list)
    severity: str = "LOW"

    def explain(self) -> str:
        lines = [f"Impact {self.overall_score:.2f} ({self.severity})"]
        for dim, val in sorted(self.breakdown.items()):
            lines.append(f"  {dim:<12} {val:.2f}")
        for v in self.sla_violations:
            lines.append(f"  SLA BREACH: {v}")
        return "\n".join(lines)


def analyze_impact(
    dimensions: Dict[str, float],
    *,
    weights: Optional[Dict[str, float]] = None,
    sla_thresholds: Optional[Dict[str, float]] = None,
) -> ImpactAnalysis:
    """Combine per-dimension impact scores (each ``0..1``) into one severity.

    Weights are renormalised over the dimensions actually supplied, so a
    partial report (say, no business signal available) is not silently scored
    as if the missing dimension were zero — a subtle way to under-report
    severity when a data source is down.
    """
    weights = dict(weights or DEFAULT_WEIGHTS)
    supplied = {k: max(0.0, min(1.0, float(v))) for k, v in dimensions.items()}
    if not supplied:
        return ImpactAnalysis(overall_score=0.0, breakdown={}, severity="NONE")

    applicable = {k: weights.get(k, 0.0) for k in supplied}
    total_w = sum(applicable.values())
    if total_w <= 0:
        # Unknown dimensions: weight them equally rather than scoring 0.
        applicable = {k: 1.0 for k in supplied}
        total_w = float(len(supplied))

    score = sum(supplied[k] * (applicable[k] / total_w) for k in supplied)

    violations = []
    for dim, threshold in (sla_thresholds or {}).items():
        if dim in supplied and supplied[dim] > threshold:
            violations.append(f"{dim} {supplied[dim]:.2f} exceeds SLA {threshold:.2f}")

    if score >= 0.7 or len(violations) >= 2:
        severity = "CRITICAL"
    elif score >= 0.45 or violations:
        severity = "HIGH"
    elif score >= 0.2:
        severity = "MODERATE"
    else:
        severity = "LOW"

    return ImpactAnalysis(
        overall_score=round(score, 4),
        breakdown=supplied,
        sla_violations=violations,
        severity=severity,
    )
