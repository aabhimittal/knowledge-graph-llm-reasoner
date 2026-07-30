"""Robust time-series hygiene for dirty industrial telemetry.

Fleet telemetry is not clean: robots have skewed clocks, drop off the network
mid-shift, re-send the same sample twice, and occasionally report ``None`` or
``NaN`` from a wedged sensor. Correlating two such series by *list position* —
as naive implementations do — silently compares samples from different points
in time and produces confident nonsense.

Everything here operates on ``[(datetime, float)]`` and is total: no input
shape raises, because a diagnosis pipeline must degrade rather than crash on
bad data. Callers check the returned overlap/quality instead.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Sequence, Tuple

Series = Sequence[Tuple[datetime, float]]
CleanSeries = List[Tuple[datetime, float]]


def _is_finite(v) -> bool:
    if v is None or isinstance(v, bool):
        return False
    try:
        f = float(v)
    except (TypeError, ValueError):
        return False
    return not (math.isnan(f) or math.isinf(f))


def _normalize_tz(ts: datetime) -> datetime:
    """Render a datetime comparable: coerce aware -> naive UTC.

    Mixing naive and aware datetimes raises ``TypeError`` on comparison in
    Python. Telemetry pipelines routinely mix them (Prometheus emits UTC-aware,
    hand-seeded fixtures are naive), so we normalise instead of exploding.
    """
    if ts.tzinfo is not None:
        return ts.astimezone(timezone.utc).replace(tzinfo=None)
    return ts


def clean(series: Series) -> CleanSeries:
    """Sort by timestamp, drop non-finite values, de-duplicate timestamps.

    - **Clock skew / out-of-order arrival:** samples are sorted by timestamp,
      so ingestion order does not matter.
    - **Duplicate samples:** a repeated timestamp keeps the *last* value
      (at-least-once delivery means retries carry the corrected value).
    - **Wedged sensors:** ``None``, ``NaN`` and ``inf`` are dropped.
    """
    if not series:
        return []
    rows = [
        (_normalize_tz(ts), float(v))
        for ts, v in series
        if isinstance(ts, datetime) and _is_finite(v)
    ]
    rows.sort(key=lambda r: r[0])
    deduped: CleanSeries = []
    for ts, v in rows:
        if deduped and deduped[-1][0] == ts:
            deduped[-1] = (ts, v)  # last write wins
        else:
            deduped.append((ts, v))
    return deduped


def align(
    a: Series, b: Series, tolerance: timedelta = timedelta(seconds=90)
) -> Tuple[List[float], List[float], List[datetime]]:
    """Align two series on shared timestamps within ``tolerance``.

    Returns ``(a_values, b_values, timestamps)`` of equal length. This is what
    makes correlation meaningful across series with different sample rates,
    gaps from an offline robot, or a few seconds of clock skew: each pair is
    matched in *time*, not by index.

    Uses a two-pointer nearest-neighbour join; each sample is consumed at most
    once, so a dense series cannot smear across a sparse one.
    """
    ca, cb = clean(a), clean(b)
    i = j = 0
    va: List[float] = []
    vb: List[float] = []
    ts_out: List[datetime] = []
    while i < len(ca) and j < len(cb):
        ta, x = ca[i]
        tb, y = cb[j]
        delta = ta - tb
        if abs(delta) <= tolerance:
            va.append(x)
            vb.append(y)
            ts_out.append(max(ta, tb))
            i += 1
            j += 1
        elif delta < timedelta(0):
            i += 1  # a lags behind b; advance a
        else:
            j += 1
    return va, vb, ts_out


def coverage(series: Series, expected_interval: timedelta) -> float:
    """Fraction of expected samples actually present, in ``[0, 1]``.

    A robot that dropped off the network for half the window yields ~0.5.
    Callers use this to refuse a confident verdict on sparse evidence.
    """
    c = clean(series)
    if len(c) < 2 or expected_interval <= timedelta(0):
        return 0.0
    span = c[-1][0] - c[0][0]
    expected = span / expected_interval + 1
    return max(0.0, min(1.0, len(c) / expected))


def is_flatline(series: Series, tol: float = 1e-9) -> bool:
    """True if every sample is (near) identical — a stuck sensor.

    A flatlined signal has zero variance: it cannot correlate with anything,
    and treating it as evidence is how false root causes get published.
    """
    c = clean(series)
    if len(c) < 2:
        return True
    vals = [v for _, v in c]
    return (max(vals) - min(vals)) <= tol


def onset(
    series: Series, k: float = 3.0, baseline_fraction: float = 0.25
) -> Optional[datetime]:
    """Timestamp of the first sustained departure from the leading baseline.

    Estimates mean/σ over the first ``baseline_fraction`` of the window, then
    returns the first timestamp exceeding ``k`` σ that *stays* out for at least
    two consecutive samples (so a single spurious spike is not an onset).

    Returns ``None`` when there is no baseline or no departure. Used to reject
    anti-causal attributions: an effect whose onset precedes the candidate
    cause cannot have been caused by it.
    """
    c = clean(series)
    if len(c) < 4:
        return None
    n_base = max(2, int(len(c) * baseline_fraction))
    base = [v for _, v in c[:n_base]]
    mu = sum(base) / len(base)
    var = sum((v - mu) ** 2 for v in base) / (len(base) - 1) if len(base) > 1 else 0.0
    sigma = math.sqrt(var)
    if sigma <= 1e-12:
        # Flat baseline: any material move off it counts as the onset.
        threshold = abs(mu) * 0.10 + 1e-9
    else:
        threshold = k * sigma
    for idx in range(n_base, len(c) - 1):
        if abs(c[idx][1] - mu) > threshold and abs(c[idx + 1][1] - mu) > threshold:
            return c[idx][0]
    return None
