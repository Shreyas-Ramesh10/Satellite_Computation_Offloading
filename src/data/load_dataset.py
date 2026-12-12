"""Load and validate the raw Starlink measurement files.

This module only *reads* data. It labels each row with the measurement run it
belongs to and stops with a clear error if the files are structurally broken.
Cleaning and combining the files happens in ``preprocess.py``.

Why ``run_id`` matters: the raw files contain two separate collection runs, and
the ``cycle`` counter restarts at 0 in the second one. ``cycle`` alone is
therefore ambiguous; the unique key is ``(run_id, cycle)``.
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

PRIMARY_RUN = "may_2026"
SECONDARY_RUN = "april_2026"

# UTC windows, start included and end excluded. A row outside both windows is an
# error, so a new or corrupted run can never be silently mixed into these two.
RUN_WINDOWS = {
    SECONDARY_RUN: (
        pd.Timestamp("2026-04-28", tz="UTC"),
        pd.Timestamp("2026-04-30", tz="UTC"),
    ),
    PRIMARY_RUN: (
        pd.Timestamp("2026-05-11", tz="UTC"),
        pd.Timestamp("2026-05-19", tz="UTC"),
    ),
}

PRIMARY_TARGET = "8.8.8.8"
SECONDARY_TARGET = "1.1.1.1"

TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

SOURCE_FILES = {
    "latency": "latency.csv",
    "upload": "throughput_Up.csv",
    "download": "throughput_Down.csv",
    "antenna": "antenna_metrics.csv",
}

# Columns the pipeline needs. Extra columns are allowed; missing ones are not.
NUMERIC_COLUMNS = {
    "latency": ["min_ms", "avg_ms", "max_ms", "loss_pct"],
    "upload": ["iperf3_ul_mbps", "speedtest_ul_mbps"],
    "download": ["iperf3_dl_mbps", "speedtest_dl_mbps", "speedtest_ping_ms"],
    "antenna": [
        "dish_dl_bps", "dish_ul_bps", "pop_ping_ms", "pop_drop_rate",
        "obstruction_pct", "uptime_s",
    ],
}
OTHER_COLUMNS = {
    "latency": ["target"],
    "upload": [
        "iperf3_ul_error", "iperf3_server_used", "speedtest_server", "speedtest_error",
    ],
    "download": [
        "iperf3_dl_error", "iperf3_server_used", "speedtest_server", "speedtest_error",
    ],
    "antenna": ["snr", "obstructed", "state", "error"],
}

# Latency has one row per ping target, so its key needs the target as well.
KEY_COLUMNS = {
    "latency": ["run_id", "cycle", "target"],
    "upload": ["run_id", "cycle"],
    "download": ["run_id", "cycle"],
    "antenna": ["run_id", "cycle"],
}


class DataValidationError(ValueError):
    """The raw data breaks an assumption the pipeline depends on."""


def assign_run_id(timestamps: pd.Series) -> pd.Series:
    """Return the run label for each UTC timestamp; fail if any has no run."""
    run_id = pd.Series(pd.NA, index=timestamps.index, dtype="string")
    for name, (start, end) in RUN_WINDOWS.items():
        run_id[(timestamps >= start) & (timestamps < end)] = name
    if run_id.isna().any():
        examples = timestamps[run_id.isna()].head(3).astype(str).tolist()
        raise DataValidationError(
            f"{run_id.isna().sum()} rows fall outside every known run, e.g. {examples}"
        )
    return run_id


def load_table(name: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load one source file, then validate it and add ``run_id``."""
    path = Path(raw_dir) / SOURCE_FILES[name]
    df = pd.read_csv(path)

    expected = ["timestamp_utc", "cycle", *NUMERIC_COLUMNS[name], *OTHER_COLUMNS[name]]
    missing = [column for column in expected if column not in df.columns]
    if missing:
        raise DataValidationError(f"{path.name}: missing expected columns {missing}")
    if df.empty:
        raise DataValidationError(f"{path.name}: file has no rows")

    # An exact format means a malformed timestamp fails loudly instead of being
    # guessed at or turned into a missing value.
    try:
        df["timestamp_utc"] = pd.to_datetime(
            df["timestamp_utc"], format=TIMESTAMP_FORMAT, utc=True
        )
    except ValueError as error:
        raise DataValidationError(f"{path.name}: invalid timestamp: {error}") from error
    if df["timestamp_utc"].isna().any():
        raise DataValidationError(f"{path.name}: blank timestamps found")
    if not pd.api.types.is_integer_dtype(df["cycle"]):
        raise DataValidationError(f"{path.name}: 'cycle' must contain only integers")

    _validate_numbers(df, name, path.name)
    df["run_id"] = assign_run_id(df["timestamp_utc"])
    _validate_keys_and_order(df, name, path.name)
    return df


def _validate_numbers(df: pd.DataFrame, name: str, filename: str) -> None:
    """Reject text or negative values. Blanks are legitimate missing data."""
    for column in NUMERIC_COLUMNS[name]:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise DataValidationError(f"{filename}: '{column}' is not numeric")
        if (df[column] < 0).any():
            raise DataValidationError(f"{filename}: '{column}' has negative values")


def _validate_keys_and_order(df: pd.DataFrame, name: str, filename: str) -> None:
    """Check that keys are unique and that time and cycle increase together."""
    keys = KEY_COLUMNS[name]
    duplicates = df.duplicated(keys).sum()
    if duplicates:
        raise DataValidationError(f"{filename}: {duplicates} duplicate rows for key {keys}")

    if name == "latency":
        unexpected = set(df["target"]) - {PRIMARY_TARGET, SECONDARY_TARGET}
        if unexpected:
            raise DataValidationError(f"{filename}: unexpected ping targets {unexpected}")

    # If the counter restarted *inside* a run window, two runs would be hiding
    # under one run_id. This catches that case.
    group_keys = ["run_id", "target"] if name == "latency" else ["run_id"]
    for group, rows in df.groupby(group_keys):
        if not rows["cycle"].is_monotonic_increasing:
            raise DataValidationError(f"{filename}: cycle goes backwards within {group}")
        if not rows["timestamp_utc"].is_monotonic_increasing:
            raise DataValidationError(f"{filename}: time goes backwards within {group}")


def load_raw_tables(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    """Load all four source files. Both runs are included and labelled."""
    return {name: load_table(name, raw_dir) for name in SOURCE_FILES}
