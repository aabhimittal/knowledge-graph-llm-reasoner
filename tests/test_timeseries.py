"""Edge cases for dirty industrial telemetry.

Every case here is something a real fleet does: robots with skewed clocks,
at-least-once delivery duplicating samples, sensors wedging, radios dropping
mid-shift, and pipelines mixing tz-aware with tz-naive timestamps.
"""

from datetime import datetime, timedelta, timezone

from kgreasoner import timeseries as ts

T0 = datetime(2025, 6, 1, 12, 0, 0)


def mk(n, step_min=1, start=T0, fn=lambda i: float(i)):
    return [(start + timedelta(minutes=i * step_min), fn(i)) for i in range(n)]


# --- clock skew / ordering -------------------------------------------------


def test_out_of_order_samples_are_sorted():
    """Robots report late; ingestion order must not affect analysis."""
    scrambled = [(T0 + timedelta(minutes=5), 5.0), (T0, 0.0), (T0 + timedelta(minutes=2), 2.0)]
    out = ts.clean(scrambled)
    assert [v for _, v in out] == [0.0, 2.0, 5.0]


def test_duplicate_timestamp_keeps_last_value():
    """At-least-once delivery: the retry carries the corrected value."""
    dup = [(T0, 1.0), (T0, 9.0), (T0 + timedelta(minutes=1), 2.0)]
    assert [v for _, v in ts.clean(dup)] == [9.0, 2.0]


def test_mixed_tz_aware_and_naive_does_not_raise():
    """Prometheus emits UTC-aware; fixtures are naive. Comparing them raises
    TypeError in Python unless normalised."""
    mixed = [
        (T0.replace(tzinfo=timezone.utc), 1.0),
        (T0 + timedelta(minutes=1), 2.0),
    ]
    out = ts.clean(mixed)
    assert len(out) == 2
    assert all(t.tzinfo is None for t, _ in out)


def test_tz_aware_offset_is_converted_not_truncated():
    """A +02:00 timestamp must land 2h earlier in UTC, not keep its wall clock."""
    tz2 = timezone(timedelta(hours=2))
    out = ts.clean([(T0.replace(tzinfo=tz2), 1.0)])
    assert out[0][0] == T0 - timedelta(hours=2)


# --- wedged sensors / bad values -------------------------------------------


def test_none_nan_and_inf_are_dropped():
    dirty = [
        (T0, 1.0),
        (T0 + timedelta(minutes=1), None),
        (T0 + timedelta(minutes=2), float("nan")),
        (T0 + timedelta(minutes=3), float("inf")),
        (T0 + timedelta(minutes=4), 5.0),
    ]
    assert [v for _, v in ts.clean(dirty)] == [1.0, 5.0]


def test_non_datetime_timestamps_are_dropped():
    assert ts.clean([("not-a-time", 1.0), (T0, 2.0)]) == [(T0, 2.0)]


def test_booleans_are_not_treated_as_numbers():
    """A bool sneaking into a float metric column is a schema bug, not data."""
    assert ts.clean([(T0, True), (T0 + timedelta(minutes=1), 3.0)]) == [
        (T0 + timedelta(minutes=1), 3.0)
    ]


def test_empty_and_single_sample_are_total():
    assert ts.clean([]) == []
    assert len(ts.clean([(T0, 1.0)])) == 1
    assert ts.align([], []) == ([], [], [])
    assert ts.coverage([], timedelta(minutes=1)) == 0.0
    assert ts.onset([]) is None


def test_flatline_detects_stuck_sensor():
    assert ts.is_flatline([(T0 + timedelta(minutes=i), 7.0) for i in range(20)])
    assert not ts.is_flatline(mk(20))
    # A single sample carries no variance information — treat as flatline.
    assert ts.is_flatline([(T0, 1.0)])


# --- alignment -------------------------------------------------------------


def test_align_matches_on_timestamps_not_index():
    """The core correctness property: pairs are matched in time.

    Here the cause series has 5 extra leading samples. Zipping by index would
    compare samples ~5 minutes apart and yield a confidently wrong correlation.
    """
    cause = mk(20)
    effect = mk(15, start=T0 + timedelta(minutes=5), fn=lambda i: float(i))
    a, b, stamps = ts.align(cause, effect, tolerance=timedelta(seconds=30))
    assert len(a) == 15
    # Each matched pair is the same instant, so cause value == index+5.
    assert a == [float(i + 5) for i in range(15)]
    assert b == [float(i) for i in range(15)]
    assert stamps[0] == T0 + timedelta(minutes=5)


def test_align_respects_tolerance():
    """1-min and 2-min sampling with a 30s tolerance matches only exact hits."""
    dense = mk(10, step_min=1)
    sparse = mk(5, step_min=2)
    a, b, _ = ts.align(dense, sparse, tolerance=timedelta(seconds=30))
    assert len(a) == 5


def test_align_survives_a_telemetry_gap():
    """Robot goes offline for 30 minutes mid-window."""
    full = mk(60)
    gapped = [(t, v) for t, v in full if not (20 <= (t - T0).total_seconds() / 60 < 50)]
    a, b, _ = ts.align(full, gapped, tolerance=timedelta(seconds=30))
    assert len(a) == len(gapped) == 30
    assert a == b  # same underlying values, correctly paired


def test_align_consumes_each_sample_once():
    """A dense series must not smear one sparse sample across many pairs."""
    dense = mk(10, step_min=1)
    single = [(T0 + timedelta(minutes=4), 99.0)]
    a, b, _ = ts.align(dense, single, tolerance=timedelta(minutes=5))
    assert len(b) == 1


def test_align_with_no_temporal_overlap_returns_empty():
    a, b, _ = ts.align(mk(10), mk(10, start=T0 + timedelta(days=1)))
    assert (a, b) == ([], [])


# --- coverage --------------------------------------------------------------


def test_coverage_flags_sparse_window():
    sparse = mk(10, step_min=5)  # expected 1-min cadence
    assert ts.coverage(sparse, timedelta(minutes=1)) < 0.3


def test_coverage_full_window_is_one():
    assert ts.coverage(mk(60), timedelta(minutes=1)) == 1.0


def test_coverage_zero_interval_does_not_divide_by_zero():
    assert ts.coverage(mk(10), timedelta(0)) == 0.0


# --- onset detection -------------------------------------------------------


def test_onset_ignores_transient_spike_and_finds_sustained_shift():
    """One bad sample is noise; two consecutive is an event."""
    vals = [5.0, 5.2, 4.8, 5.1] + [5.0, 20.0, 5.0, 5.0, 5.0, 5.0] + [25.0] * 6
    series = [(T0 + timedelta(minutes=i), v) for i, v in enumerate(vals)]
    got = ts.onset(series)
    assert got == T0 + timedelta(minutes=10)


def test_onset_returns_none_on_steady_signal():
    assert ts.onset([(T0 + timedelta(minutes=i), 5.0) for i in range(30)]) is None
