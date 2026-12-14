"""Map simulation time onto one measured Starlink run.

Time convention
---------------
One simulated second is one second of the trace. ``time_s`` counts from the
start of the run's first cycle.

Causal hold-last mapping
------------------------
Network conditions are piecewise constant. Each value is the most recent
successful measurement and stays in effect until the next one, for at most
``max_age_s`` (600 s by default). A later measurement never changes what
happened before it.

                      Realized (decides outcomes)    Observed (seen by the policy)
    throughput        from the test's own timestamp  from the next cycle onwards
    RTT               from its cycle's start         from the next cycle onwards

The delay exists because a measurement describes the link from the moment it
starts, but the device only knows the result once it has finished. Every test in
the dataset finishes before the next cycle starts.

Upload and download are held separately. If only one direction of a test
succeeded, that result is used and the other direction keeps its older value.
This matches how ``observed_conditions`` works.

Limitation: between tests the simulated link does not change, so the policy
often knows the exact realized throughput. Real links vary in between.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.preprocess import DEFAULT_MAX_AGE_S
from src.environment.network_model import (
    THROUGHPUT_TOOLS,
    NetworkConditions,
    observed_conditions,
)
from src.utils.validation import require_number


class TraceCoverageError(ValueError):
    """The trace has no valid measurement for some part of the requested time."""


@dataclass(frozen=True)
class NetworkObservation:
    """What the device knows about the link when it makes a decision.

    If ``valid`` is False, all three link values are None. The ages may still be
    given, so a policy can tell "too old" from "never measured".
    """

    valid: bool
    upload_mbps: float | None
    download_mbps: float | None
    rtt_ms: float | None
    upload_age_s: float | None
    download_age_s: float | None


class _HeldSeries:
    """Measurements of one quantity, each held until the next or until too old."""

    def __init__(self, starts_s: pd.Series, values: pd.Series, max_age_s: float) -> None:
        usable = (values > 0).to_numpy()  # False for both missing values and zeros
        self._starts = starts_s.to_numpy(dtype=float)[usable]
        self._values = values.to_numpy(dtype=float)[usable]
        self._max_age_s = max_age_s

    def _index_at(self, time_s: float) -> int:
        """Index of the last measurement at or before ``time_s``, or -1."""
        return int(np.searchsorted(self._starts, time_s, side="right")) - 1

    def value_at(self, time_s: float) -> float | None:
        index = self._index_at(time_s)
        if index < 0 or time_s - self._starts[index] > self._max_age_s:
            return None
        return float(self._values[index])

    def covers(self, start_s: float, end_s: float) -> bool:
        """Whether a valid value exists at every moment from start to end."""
        first, last = self._index_at(start_s), self._index_at(end_s)
        if first < 0:
            return False
        # Each value must last until the next one, and the final one until the end.
        points = np.append(self._starts[first : last + 1], end_s)
        return bool((np.diff(points) <= self._max_age_s).all())


class NetworkTrace:
    """One measurement run, readable by simulation time."""

    def __init__(
        self,
        trace: pd.DataFrame,
        tool: str = "speedtest",
        max_age_s: float = DEFAULT_MAX_AGE_S,
    ) -> None:
        if tool not in THROUGHPUT_TOOLS:
            raise ValueError(f"tool must be one of {THROUGHPUT_TOOLS}, got {tool!r}")
        require_number("max_age_s", max_age_s)
        if trace.empty:
            raise ValueError("The trace has no rows")
        if trace["run_id"].nunique(dropna=False) != 1:
            raise ValueError("A NetworkTrace must contain exactly one measurement run")
        if (trace["cycle"].diff().dropna() != 1).any():
            raise ValueError("Trace cycles must be consecutive, with none missing or reordered")

        self._trace = trace.reset_index(drop=True)
        self.run_id = self._trace["run_id"].iloc[0]
        self.tool = tool
        self.max_age_s = max_age_s

        cycle_times = pd.to_datetime(self._trace["timestamp_utc"], utc=True)
        test_times = pd.to_datetime(self._trace["throughput_timestamp_utc"], utc=True)
        origin = cycle_times.iloc[0]
        cycle_starts = (cycle_times - origin).dt.total_seconds()
        test_starts = (test_times - origin).dt.total_seconds()
        if not (cycle_starts.diff().dropna() > 0).all():
            raise ValueError("Trace timestamps must be strictly increasing")

        self._cycle_starts = cycle_starts.to_numpy()
        self._upload = _HeldSeries(test_starts, self._trace[f"{tool}_ul_mbps"], max_age_s)
        self._download = _HeldSeries(test_starts, self._trace[f"{tool}_dl_mbps"], max_age_s)
        self._rtt = _HeldSeries(cycle_starts, self._trace["rtt_ms"], max_age_s)
        # All decisions within one cycle share the same known values.
        self._known_by_position: dict[int, NetworkConditions | None] = {}

    @classmethod
    def from_csv(cls, path: Path, **kwargs) -> "NetworkTrace":
        """Load a file written by ``src.data.preprocess``."""
        return cls(pd.read_csv(path, low_memory=False), **kwargs)

    @property
    def duration_s(self) -> float:
        """Start of the last cycle. Its end is not recorded, so it is not used."""
        return float(self._cycle_starts[-1])

    def _check_time(self, time_s: float) -> None:
        require_number("time_s", time_s, allow_zero=True)
        if time_s > self.duration_s:
            raise ValueError(f"time_s {time_s} is after the end of the trace ({self.duration_s})")

    def realized(self, time_s: float) -> NetworkConditions | None:
        """Conditions that determine outcomes. NEVER show these to a policy."""
        self._check_time(time_s)
        upload = self._upload.value_at(time_s)
        download = self._download.value_at(time_s)
        rtt = self._rtt.value_at(time_s)
        if upload is None or download is None or rtt is None:
            return None
        return NetworkConditions(upload, download, rtt)

    def observed(self, time_s: float) -> NetworkObservation:
        """Conditions the device legitimately knows at ``time_s``."""
        self._check_time(time_s)
        position = int(np.searchsorted(self._cycle_starts, time_s, side="right")) - 1
        if position not in self._known_by_position:
            self._known_by_position[position] = observed_conditions(
                self._trace, position, self.tool, self.max_age_s
            )
        known = self._known_by_position[position]

        # Stored ages refer to the start of the cycle, so add the time since then.
        elapsed = time_s - self._cycle_starts[position]
        ages = []
        for direction in ("ul", "dl"):
            age = self._trace.at[position, f"{self.tool}_{direction}_mbps_prev_age_s"]
            ages.append(None if pd.isna(age) else float(age + elapsed))

        if known is None or any(age is None or age > self.max_age_s for age in ages):
            return NetworkObservation(False, None, None, None, *ages)
        return NetworkObservation(
            True, known.upload_mbps, known.download_mbps, known.rtt_ms, *ages
        )

    def is_covered(self, start_s: float, horizon_s: float) -> bool:
        """Whether realized conditions exist throughout the whole window."""
        self._check_time(start_s)
        require_number("horizon_s", horizon_s)
        end_s = start_s + horizon_s
        return end_s <= self.duration_s and all(
            series.covers(start_s, end_s)
            for series in (self._upload, self._download, self._rtt)
        )

    def require_coverage(self, start_s: float, horizon_s: float) -> None:
        """Raise TraceCoverageError unless the whole window is covered."""
        if not self.is_covered(start_s, horizon_s):
            raise TraceCoverageError(
                f"Run '{self.run_id}' ({self.tool}) has no valid measurements for the whole "
                f"window from {start_s} s to {start_s + horizon_s} s"
            )

    def valid_start_times(self, horizon_s: float) -> list[float]:
        """Cycle start times from which a fully covered window can begin."""
        return [float(s) for s in self._cycle_starts if self.is_covered(float(s), horizon_s)]
