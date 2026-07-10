import pytest

from kgreasoner import stats


def test_pearson_perfect_positive():
    assert stats.pearson([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)


def test_pearson_perfect_negative():
    assert stats.pearson([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_pearson_degenerate_returns_zero():
    assert stats.pearson([], []) == 0.0
    assert stats.pearson([1], [1]) == 0.0
    assert stats.pearson([1, 1, 1], [1, 2, 3]) == 0.0  # zero variance


def test_lagged_correlation_detects_lead():
    # effect is cause shifted forward by 2 steps
    cause = [0, 0, 1, 1, 1, 1, 1, 1]
    effect = [0, 0, 0, 0, 1, 1, 1, 1]
    r0 = stats.lagged_correlation(cause, effect, 0)
    r2 = stats.lagged_correlation(cause, effect, 2)
    assert r2 > r0


def test_temporal_causality_flags_causal_step():
    n = 60
    cause = [0.0 if i < 20 else 1.0 for i in range(n)]
    effect = [5.0 if i < 25 else 25.0 for i in range(n)]  # rises after cause
    out = stats.temporal_causality(cause, effect, max_lag=6)
    assert out["correlation"] > 0.8
    assert out["likely_causal"] is True
    assert out["granger_pvalue"] < 0.05


def test_temporal_causality_rejects_constant_cause():
    n = 40
    cause = [1.0] * n  # zero variance -> cannot be causal
    effect = [5.0 if i < 20 else 25.0 for i in range(n)]
    out = stats.temporal_causality(cause, effect)
    assert out["likely_causal"] is False


def test_zscore_and_anomaly_detection():
    baseline = [10, 11, 9, 10, 10, 11, 9]
    z = stats.zscore(baseline, 20)
    assert z > 3
    anomalies = stats.detect_anomalies(
        {"idle": 20, "cpu": 10.2}, {"idle": baseline, "cpu": baseline}
    )
    names = {a["metric"] for a in anomalies}
    assert "idle" in names
    assert "cpu" not in names
