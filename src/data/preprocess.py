"""Combine the raw Starlink files into one network trace per measurement run.

Run from the repository root:

    python -m src.data.preprocess                    # primary run (May 2026)
    python -m src.data.preprocess --run april_2026   # separate robustness run

The output has one row per measurement cycle (roughly one per minute).

How the columns should be interpreted
-------------------------------------
* ``rtt_ms`` is the average ping to 8.8.8.8. It is the round-trip time to a
  *public DNS endpoint*, used as a proxy. It is NOT a measured RTT to an edge
  server. ``rtt_alt_ms`` (1.1.1.1) is kept for robustness comparisons.
* ``speedtest_*_mbps`` are the primary capacity measurements. ``iperf3_*_mbps``
  are kept for sensitivity analysis. The tools measure different things, so one
  is never used to fill gaps in the other.
* A blank throughput value means "no measurement", never "0 Mbps".
  ``throughput_attempted`` and the ``*_failed`` columns say which kind of blank.
* ``<metric>_prev`` is the last usable value from an EARLIER cycle, and
  ``<metric>_prev_age_s`` is its age. These are what a decision maker could
  know at the start of the cycle. The plain ``<metric>`` column is measured
  later in the same cycle, so using it as an observation would leak the future.
  The same applies to ``rtt_*`` and the antenna columns: they are recorded
  during the cycle, not before it starts.
"""

import argparse
from pathlib import Path

import pandas as pd

from src.data.load_dataset import (
    PRIMARY_RUN,
    PRIMARY_TARGET,
    PROJECT_ROOT,
    RAW_DIR,
    RUN_WINDOWS,
    SECONDARY_TARGET,
    DataValidationError,
    load_raw_tables,
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

KEY = ["run_id", "cycle"]
THROUGHPUT_METRICS = [
    "speedtest_ul_mbps", "speedtest_dl_mbps", "iperf3_ul_mbps", "iperf3_dl_mbps",
]

# Tests are normally about 345 s apart. 600 s covers one normal interval with
# some margin, but a value expires before it could span two whole intervals.
# This is a modelling choice, not a property of the dataset.
DEFAULT_MAX_AGE_S = 600.0

# Antenna and throughput rows are stamped about 38 s after their cycle starts
# (50 s at most in this dataset). A larger offset suggests a wrong join.
MAX_ALIGNMENT_OFFSET_S = 120.0


def _latency_per_cycle(latency: pd.DataFrame) -> pd.DataFrame:
    """Turn two rows per cycle (one per ping target) into one row."""
    names = {
        PRIMARY_TARGET: {
            "avg_ms": "rtt_ms", "min_ms": "rtt_min_ms",
            "max_ms": "rtt_max_ms", "loss_pct": "ping_loss_pct",
        },
        SECONDARY_TARGET: {
            "avg_ms": "rtt_alt_ms", "min_ms": "rtt_alt_min_ms",
            "max_ms": "rtt_alt_max_ms", "loss_pct": "ping_alt_loss_pct",
        },
    }
    parts = {}
    for target, columns in names.items():
        rows = latency[latency["target"] == target]
        parts[target] = rows[[*KEY, "timestamp_utc", *columns]].rename(columns=columns)

    # An outer join keeps a cycle even if only one of the targets was recorded.
    merged = parts[PRIMARY_TARGET].merge(
        parts[SECONDARY_TARGET], on=KEY, how="outer",
        validate="one_to_one", suffixes=("", "_alt"),
    )
    both = merged["timestamp_utc"].notna() & merged["timestamp_utc_alt"].notna()
    if (merged.loc[both, "timestamp_utc"] != merged.loc[both, "timestamp_utc_alt"]).any():
        raise DataValidationError("The two ping targets disagree on a cycle's start time")
    merged["timestamp_utc"] = merged["timestamp_utc"].fillna(merged["timestamp_utc_alt"])
    return merged.drop(columns="timestamp_utc_alt")


def _throughput_per_cycle(upload: pd.DataFrame, download: pd.DataFrame) -> pd.DataFrame:
    """Combine the upload and download results of each throughput test."""
    # These describe the test itself and appear in both files, so they must agree.
    shared = ["timestamp_utc", "iperf3_server_used", "speedtest_server", "speedtest_error"]
    merged = upload[
        [*KEY, *shared, "speedtest_ul_mbps", "iperf3_ul_mbps", "iperf3_ul_error"]
    ].merge(
        download[[
            *KEY, *shared, "speedtest_dl_mbps", "speedtest_ping_ms",
            "iperf3_dl_mbps", "iperf3_dl_error",
        ]],
        on=KEY, how="outer", validate="one_to_one",
        suffixes=("", "_dl"), indicator=True,
    )
    if (merged["_merge"] != "both").any():
        raise DataValidationError("Upload and download files cover different cycles")
    for column in shared:
        left, right = merged[column], merged[f"{column}_dl"]
        if not ((left == right) | (left.isna() & right.isna())).all():
            raise DataValidationError(f"Upload and download files disagree on '{column}'")

    merged = merged.drop(columns=["_merge", *[f"{column}_dl" for column in shared]])
    return merged.rename(columns={"timestamp_utc": "throughput_timestamp_utc"})


def _antenna_per_cycle(antenna: pd.DataFrame) -> pd.DataFrame:
    """Select the dish telemetry and give ambiguous columns honest names."""
    result = antenna[[
        *KEY, "timestamp_utc", "pop_ping_ms", "pop_drop_rate", "dish_dl_bps",
        "dish_ul_bps", "snr", "obstruction_pct", "obstructed", "uptime_s",
        "state", "error",
    ]].rename(columns={
        "timestamp_utc": "antenna_timestamp_utc",
        # Traffic flowing at that moment, not the capacity of the link.
        "dish_dl_bps": "dish_dl_traffic_bps",
        "dish_ul_bps": "dish_ul_traffic_bps",
        # The raw "snr" field only holds True or blank. It is a flag, not dB.
        "snr": "snr_flag",
        "state": "dish_state",
        "error": "antenna_error",
    })
    # The nullable "boolean" type keeps True/False/missing distinct. It also
    # fails if real numbers ever appear, rather than quietly accepting them.
    for column in ["snr_flag", "obstructed"]:
        try:
            result[column] = result[column].astype("boolean")
        except (TypeError, ValueError) as error:
            raise DataValidationError(f"'{column}' is not a True/False field") from error
    return result


def _join_to_cycles(cycles: pd.DataFrame, other: pd.DataFrame, time_column: str) -> pd.DataFrame:
    """Left-join a table onto the cycles, checking that nothing is lost or shifted."""
    # A left join would silently discard rows with no matching cycle.
    orphans = other.merge(cycles[KEY], on=KEY, how="left", indicator=True)
    orphan_count = (orphans["_merge"] == "left_only").sum()
    if orphan_count:
        raise DataValidationError(f"{orphan_count} rows with '{time_column}' match no latency cycle")

    merged = cycles.merge(other, on=KEY, how="left", validate="one_to_one")
    # Timestamps differ by design, so they check the join instead of driving it.
    offset = (merged[time_column] - merged["timestamp_utc"]).dt.total_seconds()
    if ((offset < 0) | (offset > MAX_ALIGNMENT_OFFSET_S)).any():
        raise DataValidationError(
            f"'{time_column}' is not within 0-{MAX_ALIGNMENT_OFFSET_S:.0f} s of its cycle start"
        )
    return merged


def add_previous_measurement(trace: pd.DataFrame, metric: str, max_age_s: float) -> pd.DataFrame:
    """Add ``<metric>_prev`` and ``<metric>_prev_age_s`` to a single-run trace.

    Only strictly earlier cycles are used. Age is measured from the start of the
    earlier test to the start of the current cycle. If the value is too old it
    is blanked, but its age is kept so the reason for the blank stays visible.
    """
    if trace["run_id"].nunique() != 1:
        raise ValueError("Carry-forward must be applied to one run at a time")

    # Zeros are suspect readings (see build_trace), so they are not carried on.
    usable = trace.loc[trace[metric] > 0, ["cycle", "throughput_timestamp_utc", metric]]
    usable = usable.rename(columns={metric: "value", "throughput_timestamp_utc": "measured_at"})
    matched = pd.merge_asof(
        trace[["cycle", "timestamp_utc"]], usable, on="cycle",
        direction="backward",
        allow_exact_matches=False,  # exclude this cycle's own, still unknown, result
    )
    age = (matched["timestamp_utc"] - matched["measured_at"]).dt.total_seconds()

    result = trace.copy()
    result[f"{metric}_prev"] = matched["value"].where(age <= max_age_s).to_numpy()
    result[f"{metric}_prev_age_s"] = age.to_numpy()
    return result


def build_trace(
    tables: dict[str, pd.DataFrame],
    run_id: str = PRIMARY_RUN,
    max_age_s: float = DEFAULT_MAX_AGE_S,
) -> pd.DataFrame:
    """Build the one-row-per-cycle trace for a single run."""
    if max_age_s <= 0:
        raise ValueError("max_age_s must be positive")
    # Selecting one run before any join makes a cross-run match impossible.
    one_run = {name: table[table["run_id"] == run_id] for name, table in tables.items()}
    empty = [name for name, table in one_run.items() if table.empty]
    if empty:
        raise DataValidationError(f"Run '{run_id}' has no rows in: {empty}")

    trace = _latency_per_cycle(one_run["latency"])
    trace = _join_to_cycles(
        trace, _throughput_per_cycle(one_run["upload"], one_run["download"]),
        "throughput_timestamp_utc",
    )
    trace = _join_to_cycles(
        trace, _antenna_per_cycle(one_run["antenna"]), "antenna_timestamp_utc"
    )
    trace = trace.sort_values("cycle", ignore_index=True)

    # Two kinds of blank: "no test was due this cycle" and "the test failed".
    trace["throughput_attempted"] = trace["throughput_timestamp_utc"].notna()
    for metric in THROUGHPUT_METRICS:
        trace[f"{metric}_failed"] = trace["throughput_attempted"] & trace[metric].isna()
    # A recorded 0.0 is neither deleted nor changed, only flagged for the user.
    for metric in THROUGHPUT_METRICS:
        trace[f"{metric}_suspect_zero"] = trace[metric] == 0
    for metric in THROUGHPUT_METRICS:
        trace = add_previous_measurement(trace, metric, max_age_s)

    validate_trace(trace, run_id)
    first = ["run_id", "cycle", "timestamp_utc"]
    return trace[[*first, *[column for column in trace.columns if column not in first]]]


def validate_trace(trace: pd.DataFrame, run_id: str) -> None:
    """Final checks on the combined table."""
    if set(trace["run_id"]) != {run_id}:
        raise DataValidationError("Trace contains rows from another run")
    if trace["cycle"].duplicated().any():
        raise DataValidationError("Trace has duplicate cycles")
    if not trace["timestamp_utc"].is_monotonic_increasing:
        raise DataValidationError("Trace timestamps are not in order")
    start, end = RUN_WINDOWS[run_id]
    if not ((trace["timestamp_utc"] >= start) & (trace["timestamp_utc"] < end)).all():
        raise DataValidationError("Trace has timestamps outside its run window")


def quality_warnings(trace: pd.DataFrame) -> list[str]:
    """Describe imperfect but usable data. Nothing is removed or repaired."""
    warnings = []
    missing_cycles = trace["cycle"].iloc[-1] + 1 - len(trace)
    if missing_cycles:
        warnings.append(f"{missing_cycles} cycle numbers are absent from the run")
    for column, label in [("rtt_ms", PRIMARY_TARGET), ("rtt_alt_ms", SECONDARY_TARGET)]:
        if trace[column].isna().any():
            warnings.append(f"{trace[column].isna().sum()} cycles have no RTT to {label}")
    if trace["dish_state"].isna().any():
        warnings.append(f"{trace['dish_state'].isna().sum()} cycles have no antenna telemetry")

    attempted = trace["throughput_attempted"].sum()
    for metric in THROUGHPUT_METRICS:
        failed = trace[f"{metric}_failed"].sum()
        if failed:
            warnings.append(f"{metric}: {failed} of {attempted} attempted tests have no result")
        zeros = trace[f"{metric}_suspect_zero"].sum()
        if zeros:
            warnings.append(f"{metric}: {zeros} readings of exactly 0 (kept, flagged as suspect)")
        unusable = trace[f"{metric}_prev"].isna().sum()
        if unusable:
            warnings.append(f"{metric}_prev: blank in {unusable} cycles (none yet, or too old)")
    return warnings


def save_trace(trace: pd.DataFrame, output_path: Path, raw_dir: Path = RAW_DIR) -> None:
    """Write the trace as CSV, refusing to write into the raw data folder."""
    output_path = Path(output_path).resolve()
    if output_path.is_relative_to(Path(raw_dir).resolve()):
        raise ValueError("Refusing to write inside the raw data folder")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    trace.to_csv(output_path, index=False)


def print_summary(trace: pd.DataFrame, output_path: Path) -> None:
    """Print what was produced, including everything that is missing."""
    print(f"Saved:      {output_path}")
    print(f"Run:        {trace['run_id'].iloc[0]}")
    print(f"Shape:      {trace.shape[0]} rows x {trace.shape[1]} columns")
    print(f"Date range: {trace['timestamp_utc'].min()} to {trace['timestamp_utc'].max()}")
    print(f"Throughput tests attempted: {trace['throughput_attempted'].sum()}")
    print("\nColumns (type, missing values):")
    for column in trace.columns:
        print(f"  {column:<32} {str(trace[column].dtype):<20} {trace[column].isna().sum():>6}")
    print("\nWarnings:")
    for warning in quality_warnings(trace) or ["none"]:
        print(f"  - {warning}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a processed Starlink network trace.")
    parser.add_argument("--run", choices=list(RUN_WINDOWS), default=PRIMARY_RUN)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output", type=Path, help="default: data/processed/starlink_<run>.csv")
    parser.add_argument(
        "--max-age-s", type=float, default=DEFAULT_MAX_AGE_S,
        help="oldest throughput value that may be carried forward (default: %(default)s)",
    )
    args = parser.parse_args()

    output_path = args.output or PROCESSED_DIR / f"starlink_{args.run}.csv"
    trace = build_trace(load_raw_tables(args.raw_dir), args.run, args.max_age_s)
    save_trace(trace, output_path, args.raw_dir)
    print_summary(trace, output_path)


if __name__ == "__main__":
    main()
