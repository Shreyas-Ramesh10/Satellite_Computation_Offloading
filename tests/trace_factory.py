"""Builds small synthetic network traces for the tests (not a test file itself)."""

import pandas as pd

from src.data.preprocess import THROUGHPUT_METRICS, add_previous_measurement

CYCLE_S = 60
TEST_OFFSET_S = 38
CYCLES_PER_TEST = 5

# At this time the first test (38 s) is both in effect and known to the device.
READY_S = 60.0


def make_trace(n_cycles=40, changes=None, run_id="may_2026"):
    """One cycle per minute and a throughput test every fifth cycle.

    The link is constant: 40 Mbps up, 80 Mbps down and 40 ms RTT. ``changes``
    maps (cycle, column) to another value. The ``_prev`` columns come from the
    real pipeline code, after the changes have been applied.
    """
    start = pd.Timestamp("2026-05-11T12:00:00Z")
    rows = []
    for cycle in range(n_cycles):
        time = start + pd.Timedelta(seconds=cycle * CYCLE_S)
        tested = cycle % CYCLES_PER_TEST == 0
        rows.append({
            "run_id": run_id,
            "cycle": cycle,
            "timestamp_utc": time,
            "rtt_ms": 40.0,
            "throughput_timestamp_utc":
                time + pd.Timedelta(seconds=TEST_OFFSET_S) if tested else pd.NaT,
            "speedtest_ul_mbps": 40.0 if tested else float("nan"),
            "speedtest_dl_mbps": 80.0 if tested else float("nan"),
            "iperf3_ul_mbps": 8.0 if tested else float("nan"),
            "iperf3_dl_mbps": 16.0 if tested else float("nan"),
        })
    trace = pd.DataFrame(rows)
    for (cycle, column), value in (changes or {}).items():
        trace.loc[cycle, column] = value
    for metric in THROUGHPUT_METRICS:
        trace = add_previous_measurement(trace, metric, max_age_s=600)
    return trace
