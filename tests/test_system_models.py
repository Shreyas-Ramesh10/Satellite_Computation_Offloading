"""Tests for the compute, network and task models. Run with: python -m pytest

Expected values are worked out by hand from the documented equations.
"""

import numpy as np
import pandas as pd
import pytest

from src.environment.compute_model import (
    ComputeConfig,
    execution_time_s,
    local_execution_time_s,
    remote_execution_time_s,
)
from src.environment.network_model import (
    NetworkConditions,
    measured_conditions,
    network_time,
    observed_conditions,
    transfer_time_s,
)
from src.environment.task_generator import Task, TaskConfig, generate_task

NOT_POSITIVE = [0, -1, float("nan"), float("inf"), None, "5", True]


# --- Compute model --------------------------------------------------------

def test_local_and_remote_execution_time():
    config = ComputeConfig(local_cpu_ghz=2, remote_cpu_ghz=10)
    # 4e9 cycles at 2e9 cycles/s = 2 s; at 10e9 cycles/s = 0.4 s.
    assert local_execution_time_s(4e9, config) == pytest.approx(2.0)
    assert remote_execution_time_s(4e9, config) == pytest.approx(0.4)


@pytest.mark.parametrize("bad", NOT_POSITIVE)
def test_compute_model_rejects_invalid_values(bad):
    with pytest.raises(ValueError, match="cpu_cycles"):
        execution_time_s(bad, 1.0)
    with pytest.raises(ValueError, match="cpu_ghz"):
        execution_time_s(1e9, bad)
    with pytest.raises(ValueError, match="local_cpu_ghz"):
        ComputeConfig(local_cpu_ghz=bad)
    with pytest.raises(ValueError, match="remote_cpu_ghz"):
        ComputeConfig(remote_cpu_ghz=bad)


# --- Network equations ----------------------------------------------------

def test_transfer_time_converts_megabytes_to_megabits():
    # 5 MB = 40 Mbit, and 40 Mbit at 40 Mbps = 1 s.
    assert transfer_time_s(5, 40) == pytest.approx(1.0)


def test_network_time_counts_rtt_exactly_once():
    result = network_time(5, 1, NetworkConditions(upload_mbps=40, download_mbps=80, rtt_ms=30))
    assert result.upload_s == pytest.approx(1.0)
    assert result.download_s == pytest.approx(0.1)
    assert result.rtt_s == pytest.approx(0.03)
    assert result.total_s == pytest.approx(1.13)


def test_empty_result_still_costs_one_round_trip():
    result = network_time(5, 0, NetworkConditions(40, 80, 30))
    assert result.download_s == 0
    assert result.total_s == pytest.approx(1.03)


@pytest.mark.parametrize("bad", NOT_POSITIVE)
def test_network_model_rejects_invalid_values(bad):
    with pytest.raises(ValueError, match="throughput_mbps"):
        transfer_time_s(1, bad)
    for values in [(bad, 80, 30), (40, bad, 30), (40, 80, bad)]:
        with pytest.raises(ValueError):
            NetworkConditions(*values)


def test_negative_transfer_size_is_rejected():
    with pytest.raises(ValueError, match="size_mb"):
        transfer_time_s(-1, 40)


# --- Reading conditions from the trace ------------------------------------

@pytest.fixture
def trace():
    """Four cycles: tests succeed in cycles 10 and 12; cycle 13 has stale data."""
    nan = float("nan")
    return pd.DataFrame({
        "run_id": "may_2026",
        "cycle": [10, 11, 12, 13],
        "rtt_ms": [20.0, 21.0, 22.0, 23.0],
        "speedtest_ul_mbps": [40.0, nan, 50.0, nan],
        "speedtest_dl_mbps": [200.0, nan, 250.0, nan],
        "speedtest_ul_mbps_prev": [nan, 40.0, 40.0, nan],
        "speedtest_dl_mbps_prev": [nan, 200.0, 200.0, nan],
        "speedtest_ul_mbps_prev_age_s": [nan, 60.0, 120.0, 700.0],
        "speedtest_dl_mbps_prev_age_s": [nan, 60.0, 120.0, 700.0],
        "iperf3_ul_mbps": [9.0, nan, 0.0, nan],
        "iperf3_dl_mbps": [150.0, nan, 160.0, nan],
    })


def test_measured_conditions_come_from_the_same_cycle(trace):
    assert measured_conditions(trace, 2) == NetworkConditions(50, 250, 22)
    assert measured_conditions(trace, 0, tool="iperf3") == NetworkConditions(9, 150, 20)


def test_measured_conditions_without_a_usable_test_are_none(trace):
    assert measured_conditions(trace, 1) is None                 # no test in this cycle
    assert measured_conditions(trace, 2, tool="iperf3") is None  # suspect zero


def test_partly_missing_measurement_is_none(trace):
    trace.loc[2, "speedtest_dl_mbps"] = float("nan")
    assert measured_conditions(trace, 2) is None


def test_observed_conditions_use_only_past_information(trace):
    # At cycle 12 the new values (50, 250, 22) exist in the row, but the decision
    # maker only knows the older throughput and cycle 11's RTT.
    assert observed_conditions(trace, 2) == NetworkConditions(40, 200, 21)


def test_stale_observation_is_rejected(trace):
    assert observed_conditions(trace, 2, max_age_s=120) is not None  # limit is inclusive
    assert observed_conditions(trace, 2, max_age_s=119) is None
    # An old value must be refused even if preprocessing had left it in place.
    trace.loc[3, ["speedtest_ul_mbps_prev", "speedtest_dl_mbps_prev"]] = [50.0, 250.0]
    assert observed_conditions(trace, 3) is None


def test_observed_conditions_need_the_directly_preceding_cycle(trace):
    assert observed_conditions(trace, 0) is None
    assert observed_conditions(trace.drop(index=1), 1) is None  # cycle 11 removed
    trace["run_id"] = ["april_2026", "april_2026", "may_2026", "may_2026"]
    assert observed_conditions(trace, 2) is None


def test_missing_previous_rtt_is_none(trace):
    trace.loc[1, "rtt_ms"] = float("nan")
    assert observed_conditions(trace, 2) is None


@pytest.mark.parametrize("read", [measured_conditions, observed_conditions])
def test_invalid_trace_requests_are_rejected(trace, read):
    for position in [-1, 4]:
        with pytest.raises(IndexError):
            read(trace, position)
    with pytest.raises(ValueError, match="tool"):
        read(trace, 0, tool="ookla")


# --- Task generator -------------------------------------------------------

def test_same_seed_gives_same_tasks():
    first, second = np.random.default_rng(7), np.random.default_rng(7)
    tasks = [generate_task(first) for _ in range(5)]
    assert tasks == [generate_task(second) for _ in range(5)]
    assert len(set(tasks)) == 5


def test_generated_tasks_stay_inside_the_configured_ranges():
    config = TaskConfig()
    rng = np.random.default_rng(0)
    for _ in range(1000):
        task = generate_task(rng, config)
        cycles_per_bit = task.cpu_cycles / (task.input_mb * 8e6)
        assert config.input_mb[0] <= task.input_mb <= config.input_mb[1]
        assert config.output_mb[0] <= task.output_mb <= config.output_mb[1]
        assert config.deadline_s[0] <= task.deadline_s <= config.deadline_s[1]
        assert 5 - 1e-9 <= cycles_per_bit <= 100 + 1e-9


def test_equal_bounds_give_a_constant_task():
    config = TaskConfig(input_mb=(2, 2), output_mb=(0, 0), cycles_per_bit=(50, 50), deadline_s=(1, 1))
    # 2 MB * 8e6 bits/MB * 50 cycles/bit = 8e8 cycles.
    assert generate_task(np.random.default_rng(0), config) == Task(2, 0, 8e8, 1)


@pytest.mark.parametrize("bad_range", [(2, 1), (0, 1), (-1, 1), (1, float("nan")), (1,), 5])
def test_invalid_task_ranges_are_rejected(bad_range):
    with pytest.raises(ValueError, match="input_mb"):
        TaskConfig(input_mb=bad_range)


@pytest.mark.parametrize("field", ["input_mb", "output_mb", "cpu_cycles", "deadline_s"])
def test_invalid_task_values_are_rejected(field):
    values = {"input_mb": 1, "output_mb": 1, "cpu_cycles": 1e9, "deadline_s": 1}
    with pytest.raises(ValueError, match=field):
        Task(**{**values, field: -1})
