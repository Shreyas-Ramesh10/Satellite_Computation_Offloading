"""Tests for the data pipeline. Run from the repository root: python -m pytest

Most tests use a tiny invented dataset, so the correct answer is known exactly.
The last test uses the real files and is skipped if they are not present.
"""

import pandas as pd
import pytest

from src.data.load_dataset import (
    PRIMARY_RUN,
    RAW_DIR,
    SECONDARY_RUN,
    SOURCE_FILES,
    DataValidationError,
    load_raw_tables,
)
from src.data.preprocess import build_trace, quality_warnings, save_trace

N_CYCLES = 16
FAILED_CYCLE = 5  # Speedtest fails here in the May run
ZERO_CYCLE = 10   # iperf3 upload reads exactly 0 here in the May run


def _stamp(time):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture
def raw_dir(tmp_path):
    """Two runs with the SAME cycle numbers but clearly different values."""
    rows = {name: [] for name in SOURCE_FILES}
    runs = [("2026-04-28T12:00:00Z", 1000.0), ("2026-05-11T12:00:00Z", 0.0)]
    for start, base in runs:
        is_may = base == 0.0
        for cycle in range(N_CYCLES):
            time = pd.Timestamp(start) + pd.Timedelta(minutes=cycle)
            later = _stamp(time + pd.Timedelta(seconds=38))
            for target, extra in [("8.8.8.8", 20), ("1.1.1.1", 30)]:
                rtt = base + extra + cycle
                rows["latency"].append({
                    "timestamp_utc": _stamp(time), "cycle": cycle, "target": target,
                    "min_ms": rtt - 1, "avg_ms": rtt, "max_ms": rtt + 1, "loss_pct": 0.0,
                })
            rows["antenna"].append({
                "timestamp_utc": later, "cycle": cycle, "dish_dl_bps": 1.0,
                "dish_ul_bps": 1.0, "pop_ping_ms": 20.0, "pop_drop_rate": 0.0,
                "snr": None if cycle == 3 else True, "obstruction_pct": 0.0,
                "obstructed": False, "uptime_s": 1, "state": "CONNECTED", "error": None,
            })
            if cycle % 5 == 0:
                failed = is_may and cycle == FAILED_CYCLE
                zero = is_may and cycle == ZERO_CYCLE
                shared = {
                    "timestamp_utc": later, "cycle": cycle, "iperf3_server_used": "server",
                    "speedtest_server": None if failed else "Athens",
                    "speedtest_error": "parse error" if failed else None,
                }
                rows["upload"].append({
                    **shared, "iperf3_ul_error": None,
                    "iperf3_ul_mbps": 0.0 if zero else base + 9 + cycle,
                    "speedtest_ul_mbps": None if failed else base + 40 + cycle,
                })
                rows["download"].append({
                    **shared, "iperf3_dl_error": None, "iperf3_dl_mbps": base + 100 + cycle,
                    "speedtest_dl_mbps": None if failed else base + 200 + cycle,
                    "speedtest_ping_ms": None if failed else 40.0,
                })
    for name, filename in SOURCE_FILES.items():
        pd.DataFrame(rows[name]).to_csv(tmp_path / filename, index=False)
    return tmp_path


def _may_trace(raw_dir, **kwargs):
    return build_trace(load_raw_tables(raw_dir), PRIMARY_RUN, **kwargs).set_index("cycle")


def _edit(raw_dir, name, change):
    """Apply ``change`` to one raw test file, to simulate corrupted data."""
    path = raw_dir / SOURCE_FILES[name]
    change(pd.read_csv(path)).to_csv(path, index=False)


# --- Run separation -------------------------------------------------------

def test_runs_with_identical_cycle_numbers_stay_separate(raw_dir):
    tables = load_raw_tables(raw_dir)
    may = build_trace(tables, PRIMARY_RUN)
    april = build_trace(tables, SECONDARY_RUN)
    assert len(may) == len(april) == N_CYCLES
    value_columns = ["rtt_ms", "rtt_alt_ms", "speedtest_ul_mbps", "speedtest_ul_mbps_prev"]
    # April values are all at least 1000 in the fixture and May values are not.
    assert may[value_columns].max().max() < 1000
    assert april[value_columns].min().min() >= 1000


def test_carry_forward_does_not_cross_into_a_new_run(raw_dir):
    # Even with no effective age limit, May must not start with April's value.
    trace = _may_trace(raw_dir, max_age_s=1e12)
    assert pd.isna(trace.loc[0, "speedtest_ul_mbps_prev"])


def test_row_outside_known_runs_is_rejected(raw_dir):
    def change(df):
        df.loc[len(df) - 1, "timestamp_utc"] = "2026-06-01T00:00:00Z"
        return df
    _edit(raw_dir, "antenna", change)
    with pytest.raises(DataValidationError, match="outside every known run"):
        load_raw_tables(raw_dir)


def test_counter_restart_inside_a_run_is_rejected(raw_dir):
    def change(df):
        df.loc[len(df) - 1, "cycle"] = -1
        return df
    _edit(raw_dir, "antenna", change)
    with pytest.raises(DataValidationError, match="goes backwards"):
        load_raw_tables(raw_dir)


# --- Alignment ------------------------------------------------------------

def test_values_land_on_the_right_cycle(raw_dir):
    trace = _may_trace(raw_dir)
    assert trace.loc[7, "rtt_ms"] == 27      # 8.8.8.8 is the primary RTT
    assert trace.loc[7, "rtt_alt_ms"] == 37  # 1.1.1.1 is the alternative
    assert trace.loc[10, "speedtest_ul_mbps"] == 50
    assert trace.loc[10, "speedtest_dl_mbps"] == 210
    assert trace.loc[10, "iperf3_dl_mbps"] == 110


def test_shifted_timestamps_are_rejected(raw_dir):
    def change(df):
        late = pd.to_datetime(df["timestamp_utc"]) + pd.Timedelta(minutes=10)
        return df.assign(timestamp_utc=late.map(_stamp))
    _edit(raw_dir, "antenna", change)
    with pytest.raises(DataValidationError, match="cycle start"):
        build_trace(load_raw_tables(raw_dir))


def test_measurement_without_a_cycle_is_not_silently_dropped(raw_dir):
    _edit(raw_dir, "latency", lambda df: df[df["cycle"] != 10])
    with pytest.raises(DataValidationError, match="match no latency cycle"):
        build_trace(load_raw_tables(raw_dir))


# --- Missing throughput ---------------------------------------------------

def test_missing_throughput_stays_missing(raw_dir):
    trace = _may_trace(raw_dir)
    # Cycle 5: a test ran and failed.
    assert pd.isna(trace.loc[FAILED_CYCLE, "speedtest_ul_mbps"])
    assert trace.loc[FAILED_CYCLE, "throughput_attempted"]
    assert trace.loc[FAILED_CYCLE, "speedtest_ul_mbps_failed"]
    # The iperf3 result from that cycle survives and does not fill the gap.
    assert trace.loc[FAILED_CYCLE, "iperf3_ul_mbps"] == 14
    # Cycle 6: no test was due, which is not a failure.
    assert pd.isna(trace.loc[6, "speedtest_ul_mbps"])
    assert not trace.loc[6, "throughput_attempted"]
    assert not trace.loc[6, "speedtest_ul_mbps_failed"]


def test_previous_value_excludes_the_current_cycle(raw_dir):
    trace = _may_trace(raw_dir)
    # At cycle 15 the newest finished test is cycle 10 (50 Mbps), not 15 (55).
    assert trace.loc[15, "speedtest_ul_mbps"] == 55
    assert trace.loc[15, "speedtest_ul_mbps_prev"] == 50
    assert trace.loc[15, "speedtest_ul_mbps_prev_age_s"] == 5 * 60 - 38


def test_previous_value_expires_but_keeps_its_age(raw_dir):
    trace = _may_trace(raw_dir, max_age_s=300)
    # Cycle 5 failed, so cycle 0 is the source: 262 s old at cycle 5, 322 s at 6.
    assert trace.loc[5, "speedtest_ul_mbps_prev"] == 40
    assert pd.isna(trace.loc[6, "speedtest_ul_mbps_prev"])
    assert trace.loc[6, "speedtest_ul_mbps_prev_age_s"] == 322


def test_zero_is_kept_and_flagged_but_not_carried(raw_dir):
    trace = _may_trace(raw_dir)
    assert trace.loc[ZERO_CYCLE, "iperf3_ul_mbps"] == 0
    assert trace.loc[ZERO_CYCLE, "iperf3_ul_mbps_suspect_zero"]
    assert trace.loc[ZERO_CYCLE + 1, "iperf3_ul_mbps_prev"] == 14


# --- Input validation -----------------------------------------------------

def test_missing_column_is_rejected(raw_dir):
    _edit(raw_dir, "upload", lambda df: df.drop(columns="speedtest_ul_mbps"))
    with pytest.raises(DataValidationError, match="speedtest_ul_mbps"):
        load_raw_tables(raw_dir)


def test_duplicate_key_is_rejected(raw_dir):
    _edit(raw_dir, "latency", lambda df: pd.concat([df, df.tail(1)]))
    with pytest.raises(DataValidationError, match="duplicate"):
        load_raw_tables(raw_dir)


@pytest.mark.parametrize("bad_value", ["not a time", None])
def test_bad_timestamp_is_rejected(raw_dir, bad_value):
    def change(df):
        df.loc[2, "timestamp_utc"] = bad_value
        return df
    _edit(raw_dir, "download", change)
    with pytest.raises(DataValidationError, match="timestamp"):
        load_raw_tables(raw_dir)


# --- Output ---------------------------------------------------------------

def test_snr_is_a_flag_not_a_number(raw_dir):
    trace = _may_trace(raw_dir)
    assert "snr" not in trace.columns
    assert trace["snr_flag"].dtype == "boolean"
    assert pd.isna(trace.loc[3, "snr_flag"])


def test_numeric_snr_is_rejected(raw_dir):
    _edit(raw_dir, "antenna", lambda df: df.assign(snr=9.5))
    with pytest.raises(DataValidationError, match="snr_flag"):
        build_trace(load_raw_tables(raw_dir))


def test_saving_into_the_raw_folder_is_refused(raw_dir):
    trace = build_trace(load_raw_tables(raw_dir))
    with pytest.raises(ValueError, match="raw data folder"):
        save_trace(trace, raw_dir / "trace.csv", raw_dir)


def test_saved_file_keeps_missing_values_missing(raw_dir, tmp_path_factory):
    trace = build_trace(load_raw_tables(raw_dir))
    path = tmp_path_factory.mktemp("processed") / "trace.csv"
    save_trace(trace, path, raw_dir)
    saved = pd.read_csv(path)
    assert list(saved.columns) == list(trace.columns)
    assert saved.isna().sum().tolist() == trace.isna().sum().tolist()


@pytest.mark.skipif(
    not all((RAW_DIR / name).exists() for name in SOURCE_FILES.values()),
    reason="real raw dataset is not available",
)
def test_real_primary_run():
    tables = load_raw_tables()
    trace = build_trace(tables, PRIMARY_RUN)
    latency = tables["latency"]
    expected = latency[(latency["run_id"] == PRIMARY_RUN) & (latency["target"] == "8.8.8.8")]
    # Every cycle is present, with its original RTT.
    assert trace["cycle"].tolist() == expected["cycle"].tolist()
    assert trace["rtt_ms"].tolist() == expected["avg_ms"].tolist()
    # Every Speedtest result in the raw file is present, and no extra ones.
    upload = tables["upload"]
    raw_values = upload.loc[upload["run_id"] == PRIMARY_RUN, "speedtest_ul_mbps"].dropna()
    assert trace["speedtest_ul_mbps"].dropna().tolist() == raw_values.tolist()
    assert trace["timestamp_utc"].min() >= pd.Timestamp("2026-05-11", tz="UTC")
    assert any("speedtest_ul_mbps" in warning for warning in quality_warnings(trace))
