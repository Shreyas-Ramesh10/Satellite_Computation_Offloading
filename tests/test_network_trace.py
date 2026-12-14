"""Tests for mapping simulation time onto the trace. Run with: python -m pytest

In the synthetic trace, cycles start every 60 s and tests start at 38 s, 338 s,
638 s, ... (see trace_factory.py).
"""

import pandas as pd
import pytest

from src.data.load_dataset import PROJECT_ROOT
from src.environment.network_model import NetworkConditions
from src.environment.network_trace import NetworkTrace, TraceCoverageError
from tests.trace_factory import make_trace

NAN = float("nan")
FAILED_TEST_5 = {(5, "speedtest_ul_mbps"): NAN, (5, "speedtest_dl_mbps"): NAN}
REAL_TRACE = PROJECT_ROOT / "data" / "processed" / "starlink_may_2026.csv"


def test_realized_throughput_changes_exactly_at_the_test_timestamp():
    network = NetworkTrace(make_trace(changes={(5, "speedtest_ul_mbps"): 50.0}))
    assert network.realized(337.9).upload_mbps == 40  # not affected by the later test
    assert network.realized(338.0).upload_mbps == 50
    assert network.realized(600.0).upload_mbps == 50


def test_observation_lags_until_the_next_cycle():
    network = NetworkTrace(make_trace(changes={
        (5, "speedtest_ul_mbps"): 50.0, (5, "rtt_ms"): 99.0,
    }))
    # Cycle 5 runs from 300 s to 360 s. Its own results are in effect by 350 s,
    # but the device cannot know them yet.
    assert network.realized(350) == NetworkConditions(50, 80, 99)
    during = network.observed(350)
    assert (during.upload_mbps, during.rtt_ms) == (40, 40)
    after = network.observed(360)
    assert (after.upload_mbps, after.rtt_ms) == (50, 99)


def test_observation_age_grows_within_a_cycle():
    network = NetworkTrace(make_trace())
    assert network.observed(60).upload_age_s == pytest.approx(22)   # 60 - 38
    assert network.observed(119).upload_age_s == pytest.approx(81)  # 119 - 38


def test_nothing_is_known_before_the_first_measurement():
    network = NetworkTrace(make_trace())
    assert network.realized(37) is None
    observation = network.observed(50)
    assert not observation.valid
    assert observation.upload_mbps is None and observation.upload_age_s is None


def test_future_measurements_never_change_an_observation():
    original = make_trace()
    # Rewrite every measurement from cycle 10 (600 s) onwards.
    future = {
        (cycle, column): 7.0
        for cycle in range(10, len(original))
        for column in ["rtt_ms", "speedtest_ul_mbps", "speedtest_dl_mbps"]
        if pd.notna(original.loc[cycle, column])
    }
    first, second = NetworkTrace(original), NetworkTrace(make_trace(changes=future))
    for time_s in range(0, 660):  # includes cycle 10 itself, still unknown then
        assert first.observed(time_s) == second.observed(time_s)
    for time_s in range(0, 600):
        assert first.realized(time_s) == second.realized(time_s)
    assert first.observed(660) != second.observed(660)


# --- Missing and stale measurements ---------------------------------------

def test_failed_test_holds_the_old_value_until_it_is_too_old():
    # Test 5 (338 s) fails, so the 38 s value is held, up to 638 s. A new test
    # starts at exactly 638 s, so there is no uncovered moment.
    network = NetworkTrace(make_trace(changes=FAILED_TEST_5))
    assert network.realized(637).upload_mbps == 40
    assert network.is_covered(60, 1000)


def test_stale_values_expire_for_both_views():
    network = NetworkTrace(make_trace(changes=FAILED_TEST_5), max_age_s=500)
    assert network.realized(538).upload_mbps == 40  # exactly 500 s old
    assert network.realized(539) is None
    assert network.observed(538).valid
    # Cycle 8 (480-540 s) began with a valid value that expires during the cycle.
    expired = network.observed(539)
    assert not expired.valid
    assert expired.upload_mbps is None
    assert expired.upload_age_s == pytest.approx(501)


def test_uncovered_windows_are_rejected():
    network = NetworkTrace(make_trace(changes=FAILED_TEST_5), max_age_s=500)
    assert network.is_covered(60, 478)      # ends at 538 s
    assert not network.is_covered(60, 479)  # ends one second too late
    assert not network.is_covered(600, 100)  # starts inside the gap
    assert network.is_covered(638, 100)
    assert not network.is_covered(0, 100)   # before the first test
    with pytest.raises(TraceCoverageError):
        network.require_coverage(60, 1000)


def test_window_may_not_run_past_the_end_of_the_run():
    network = NetworkTrace(make_trace(n_cycles=10))  # last cycle starts at 540 s
    assert network.is_covered(60, 480)
    assert not network.is_covered(60, 481)


def test_valid_start_times_are_all_covered():
    network = NetworkTrace(make_trace(n_cycles=10))
    assert network.valid_start_times(300) == [60, 120, 180, 240]


def test_zero_throughput_is_never_used():
    network = NetworkTrace(make_trace(changes={(5, "iperf3_ul_mbps"): 0.0}), tool="iperf3")
    assert network.realized(400).upload_mbps == 8
    assert network.observed(400).upload_mbps == 8


def test_each_direction_holds_its_own_last_success():
    network = NetworkTrace(
        make_trace(changes={(5, "iperf3_ul_mbps"): NAN, (5, "iperf3_dl_mbps"): 20.0}),
        tool="iperf3",
    )
    assert network.realized(400) == NetworkConditions(8, 20, 40)
    observation = network.observed(400)
    assert (observation.upload_mbps, observation.download_mbps) == (8, 20)
    assert observation.upload_age_s > observation.download_age_s


# --- Separation -----------------------------------------------------------

def test_tools_are_never_mixed():
    trace = make_trace(changes=FAILED_TEST_5)
    assert NetworkTrace(trace, "speedtest").realized(400) == NetworkConditions(40, 80, 40)
    assert NetworkTrace(trace, "iperf3").realized(400) == NetworkConditions(8, 16, 40)
    # iperf3 succeeded in cycle 5, but must not rescue a stale Speedtest value.
    assert NetworkTrace(trace, "speedtest", max_age_s=300).realized(400) is None


def test_multiple_runs_or_missing_cycles_are_rejected():
    both = pd.concat([make_trace(run_id="april_2026"), make_trace()])
    with pytest.raises(ValueError, match="exactly one"):
        NetworkTrace(both)
    with pytest.raises(ValueError, match="consecutive"):
        NetworkTrace(make_trace().drop(index=3))


def test_invalid_requests_are_rejected():
    network = NetworkTrace(make_trace())
    for time_s in [-1, NAN, network.duration_s + 1]:
        with pytest.raises(ValueError):
            network.realized(time_s)
        with pytest.raises(ValueError):
            network.observed(time_s)
    with pytest.raises(ValueError, match="tool"):
        NetworkTrace(make_trace(), tool="ookla")
    with pytest.raises(ValueError, match="no rows"):
        NetworkTrace(make_trace().iloc[:0])


@pytest.mark.skipif(not REAL_TRACE.exists(), reason="processed dataset is not available")
@pytest.mark.parametrize("tool", ["speedtest", "iperf3"])
def test_both_views_agree_on_the_real_trace(tool):
    """At a cycle's start, the known throughput IS the one in effect."""
    network = NetworkTrace.from_csv(REAL_TRACE, tool=tool)
    checked = 0
    for start_s in network.valid_start_times(1.0):
        observed, realized = network.observed(start_s), network.realized(start_s)
        if observed.valid:
            assert observed.upload_mbps == realized.upload_mbps
            assert observed.download_mbps == realized.download_mbps
            checked += 1
    assert checked > 8000
