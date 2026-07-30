"""Guarded causal attribution with rival-hypothesis ranking.

Correlation plus a lag test is enough to *nominate* a root cause, never enough
to *publish* one. In a real fleet the failure mode is not a missing signal, it
is an over-confident one:

- Two deployments ship in the same change window and both correlate with the
  incident. A naive reasoner blames whichever scores 0.01 higher. The honest
  answer is "confounded — these cannot be separated from this evidence".
- The metric was already climbing before the deployment landed. Correlation is
  high, causation is impossible.
- The "signal" comes from a flatlined sensor or four surviving samples.

This module turns those into explicit verdicts rather than silent mistakes.
Every guard downgrades a verdict; none of them fabricate one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

from . import stats, timeseries
from .timeseries import Series

# Minimum aligned sample pairs before a correlation means anything.
MIN_OVERLAP = 8
# Minimum telemetry coverage; below this the window is too sparse to trust.
MIN_COVERAGE = 0.5
# A rival within this correlation margin of the leader is not separable.
CONFOUND_MARGIN = 0.10


class Verdict(str, Enum):
    ATTRIBUTED = "attributed"
    CONFOUNDED = "confounded"
    UNATTRIBUTED = "unattributed"
    INSUFFICIENT_DATA = "insufficient_data"


@dataclass
class Evidence:
    """Per-candidate causal evidence, with every disqualification recorded."""

    candidate_id: str
    correlation: float = 0.0
    best_lag: int = 0
    granger_pvalue: float = 1.0
    overlap: int = 0
    coverage: float = 0.0
    likely_causal: bool = False
    disqualifiers: List[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        """Ranking score; disqualified candidates never outrank valid ones."""
        if self.disqualifiers or not self.likely_causal:
            return 0.0
        return max(0.0, self.correlation)


@dataclass
class Attribution:
    """The result of weighing every rival hypothesis against each other."""

    verdict: Verdict
    ranked: List[Evidence]
    leader: Optional[Evidence] = None
    rivals: List[Evidence] = field(default_factory=list)
    reason: str = ""

    @property
    def is_actionable(self) -> bool:
        """Only a clean single attribution justifies an automated rollback."""
        return self.verdict is Verdict.ATTRIBUTED


def assess(
    candidate_id: str,
    cause: Series,
    effect: Series,
    *,
    cause_time: Optional[datetime] = None,
    expected_interval: timedelta = timedelta(minutes=1),
    tolerance: timedelta = timedelta(seconds=90),
    max_lag: int = 8,
) -> Evidence:
    """Score one candidate cause against an observed effect.

    ``cause_time`` (when the change actually landed) enables the anti-causal
    check: if the effect's onset precedes it, the candidate is disqualified no
    matter how well the two series correlate.
    """
    ev = Evidence(candidate_id=candidate_id)

    cause_clean = timeseries.clean(cause)
    effect_clean = timeseries.clean(effect)
    if not cause_clean or not effect_clean:
        ev.disqualifiers.append("no_data")
        return ev

    # Align in time, not by index — differing sample rates and gaps are normal.
    cv, evals, _ = timeseries.align(cause_clean, effect_clean, tolerance=tolerance)
    ev.overlap = len(cv)
    ev.coverage = timeseries.coverage(effect_clean, expected_interval)

    if ev.overlap < MIN_OVERLAP:
        ev.disqualifiers.append("insufficient_overlap")
        return ev
    if ev.coverage < MIN_COVERAGE:
        ev.disqualifiers.append("sparse_telemetry")
    if timeseries.is_flatline(cause_clean):
        ev.disqualifiers.append("flatline_cause")
    if timeseries.is_flatline(effect_clean):
        ev.disqualifiers.append("flatline_effect")

    result = stats.temporal_causality(cv, evals, max_lag=max_lag)
    ev.correlation = result["correlation"]
    ev.best_lag = result["best_lag"]
    ev.granger_pvalue = result["granger_pvalue"]
    ev.likely_causal = bool(result["likely_causal"])

    # Anti-causal guard: an effect already underway cannot be caused by a later
    # change. This is the single most common false positive in change attribution.
    if cause_time is not None:
        effect_onset = timeseries.onset(effect_clean)
        if effect_onset is not None:
            landed = timeseries._normalize_tz(cause_time)
            if effect_onset < landed - tolerance:
                ev.disqualifiers.append("effect_precedes_cause")

    if ev.disqualifiers:
        ev.likely_causal = False
    return ev


def rank(
    evidences: Sequence[Evidence], confound_margin: float = CONFOUND_MARGIN
) -> Attribution:
    """Weigh rival hypotheses and return a verdict that admits uncertainty.

    - No viable candidate -> ``UNATTRIBUTED`` (or ``INSUFFICIENT_DATA`` when
      every candidate failed for data-quality reasons rather than on the merits).
    - Two or more viable candidates within ``confound_margin`` -> ``CONFOUNDED``:
      the change window bundled multiple deployments and this evidence cannot
      separate them. Escalate to a human or stagger the next rollout.
    - One clear leader -> ``ATTRIBUTED``.
    """
    # Score descending, then candidate id ascending — a stable, predictable
    # order so a tie does not reshuffle between runs or between callers.
    ordered = sorted(evidences, key=lambda e: (-e.score, e.candidate_id))
    viable = [e for e in ordered if e.score > 0.0]

    if not viable:
        data_blocked = {"insufficient_overlap", "sparse_telemetry", "no_data"}
        if ordered and all(
            any(d in data_blocked for d in e.disqualifiers) for e in ordered
        ):
            return Attribution(
                verdict=Verdict.INSUFFICIENT_DATA,
                ranked=ordered,
                reason="Telemetry too sparse or too short to attribute a cause.",
            )
        return Attribution(
            verdict=Verdict.UNATTRIBUTED,
            ranked=ordered,
            reason="No candidate showed a causal signature for this symptom.",
        )

    leader = viable[0]
    tied = [e for e in viable[1:] if (leader.score - e.score) <= confound_margin]
    if tied:
        names = ", ".join([leader.candidate_id] + [t.candidate_id for t in tied])
        return Attribution(
            verdict=Verdict.CONFOUNDED,
            ranked=ordered,
            leader=leader,
            rivals=tied,
            reason=(
                f"Confounded change window: {names} are statistically "
                f"indistinguishable (within {confound_margin:.2f} correlation). "
                "Stagger these deployments or bisect to separate them."
            ),
        )
    return Attribution(
        verdict=Verdict.ATTRIBUTED,
        ranked=ordered,
        leader=leader,
        reason=(
            f"{leader.candidate_id} leads the next hypothesis by "
            f"{leader.score - (viable[1].score if len(viable) > 1 else 0.0):.2f} "
            "correlation with a lagged causal signature."
        ),
    )
