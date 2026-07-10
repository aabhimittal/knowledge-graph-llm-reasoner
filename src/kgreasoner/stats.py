"""Lightweight statistics for causal attribution.

The design document reaches for numpy, scipy and statsmodels (Pearson
correlation + a Granger causality test). Those are heavy optional
dependencies, so this module provides pure-Python implementations that are good
enough to power the reasoning demo and the test-suite while keeping the package
installable with zero third-party requirements.

If numpy/statsmodels are available they can be swapped in behind the same
function signatures.
"""

from __future__ import annotations

import math
from typing import List, Sequence


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    """Pearson correlation coefficient of two equal-length series.

    Returns 0.0 for degenerate inputs (empty, mismatched length, or zero
    variance) rather than raising, so callers can treat it as a score.
    """
    n = min(len(x), len(y))
    if n < 2:
        return 0.0
    x = list(x[:n])
    y = list(y[:n])
    mx, my = _mean(x), _mean(y)
    num = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    denx = math.sqrt(sum((xi - mx) ** 2 for xi in x))
    deny = math.sqrt(sum((yi - my) ** 2 for yi in y))
    if denx == 0 or deny == 0:
        return 0.0
    return num / (denx * deny)


def lagged_correlation(cause: Sequence[float], effect: Sequence[float], lag: int) -> float:
    """Correlation of ``cause`` shifted forward by ``lag`` against ``effect``.

    A high positive value means moving ``cause`` earlier lines it up with
    ``effect`` — i.e. cause precedes effect, the temporal signature of
    causation.
    """
    if lag < 0:
        raise ValueError("lag must be >= 0")
    if lag == 0:
        return pearson(cause, effect)
    n = min(len(cause), len(effect))
    if n - lag < 2:
        return 0.0
    return pearson(cause[: n - lag], effect[lag:])


def temporal_causality(
    cause: Sequence[float], effect: Sequence[float], max_lag: int = 5
) -> dict:
    """A Granger-style, dependency-free temporal-causality heuristic.

    Causation leaves a temporal signature: the cause moves *before* the effect.
    We measure this with cross-correlation: for each lag ``L`` we align
    ``cause[t]`` with ``effect[t+L]``. If the correlation peaks at a *positive*
    lag (the effect trails the cause) and is strong, we treat the relationship
    as likely causal and synthesise a pseudo p-value from the peak strength.

    This is not a substitute for a real Granger F-test, but it makes the same
    decision on clean signals and keeps the package dependency-free. A constant
    cause (zero variance) correlates at 0 everywhere and is never causal.
    """
    max_lag = max(1, min(max_lag, len(cause) - 2, len(effect) - 2))
    corrs = {lag: lagged_correlation(cause, effect, lag) for lag in range(0, max_lag + 1)}
    best_lag = max(corrs, key=lambda lag: corrs[lag])
    best_strength = corrs[best_lag]

    if best_strength <= 0:
        p_value = 1.0
    else:
        # Strong peak correlation -> tiny p-value (monotonic, bounded in (0, 1]).
        p_value = max(1e-4, math.exp(-8.0 * best_strength))
    return {
        "correlation": pearson(cause, effect),
        "best_lag": best_lag,
        "best_strength": best_strength,
        "granger_pvalue": p_value,
        # The effect must trail the cause (best_lag >= 1) with a strong peak.
        "likely_causal": bool(best_lag >= 1 and best_strength > 0.6),
    }


def zscore(baseline: Sequence[float], value: float) -> float:
    """Z-score of ``value`` against a baseline sample."""
    if len(baseline) < 2:
        return 0.0
    mu = _mean(baseline)
    var = sum((b - mu) ** 2 for b in baseline) / (len(baseline) - 1)
    sigma = math.sqrt(var)
    if sigma == 0:
        return 0.0
    return (value - mu) / sigma


def detect_anomalies(metrics: dict, baseline: dict, threshold: float = 3.0) -> List[dict]:
    """Flag metrics whose z-score against a baseline exceeds ``threshold``.

    Mirrors the Kubeflow ``detect_anomalies`` component from the design doc.
    """
    anomalies = []
    for name, value in metrics.items():
        base = baseline.get(name)
        if not base:
            continue
        z = zscore(base, value)
        if abs(z) > threshold:
            anomalies.append(
                {
                    "metric": name,
                    "value": value,
                    "expected": _mean(base),
                    "zscore": z,
                    "severity": "high" if abs(z) > 5 else "medium",
                }
            )
    return anomalies
