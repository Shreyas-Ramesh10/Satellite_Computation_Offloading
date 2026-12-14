"""Network model: how long does offloading spend on the satellite link?

    upload time   [s] = input size  [MB] * 8 / upload throughput   [Mbps]
    download time [s] = output size [MB] * 8 / download throughput [Mbps]
    network time  [s] = upload time + download time + ONE round trip

Units: 1 MB = 1e6 bytes and 1 Mbps = 1e6 bits per second, so the factor 8 is
simply bits per byte.

Why exactly one RTT
-------------------
RTT is a round trip. The request travels to the server (about half an RTT) and
the result travels back (about the other half). Adding an RTT to the upload AND
to the download would count it twice. PoP ping and jitter are not added either:
PoP ping covers part of the same path, and jitter is already in the average RTT.

Assumptions and limitations
---------------------------
* RTT to 8.8.8.8 stands in for the RTT to the edge server. It is a proxy.
* Speedtest throughput is treated as the speed the transfer really achieves, so
  protocol overhead and retransmissions are not added again.
* The connection is already open (no handshake) and runs at full speed from the
  start (no TCP slow start). This makes SMALL transfers look faster than reality.
* Conditions stay constant during one task.

Two views of the network
------------------------
* ``measured_conditions``: what the link really did in a cycle. Use it to work
  out what an offloaded task experiences.
* ``observed_conditions``: what was already known when the cycle started. Use it
  for decisions. Using the measured view there would leak future information.

Both return None when there is no trustworthy value. They never substitute zero,
an average, or a result from the other measurement tool.
"""

from dataclasses import dataclass

import pandas as pd

from src.data.preprocess import DEFAULT_MAX_AGE_S
from src.utils.validation import require_number

BITS_PER_BYTE = 8
MS_PER_S = 1000
THROUGHPUT_TOOLS = ("speedtest", "iperf3")


@dataclass(frozen=True)
class NetworkConditions:
    """Link state for one task. Cannot be created from missing or zero values."""

    upload_mbps: float
    download_mbps: float
    rtt_ms: float

    def __post_init__(self) -> None:
        require_number("upload_mbps", self.upload_mbps)
        require_number("download_mbps", self.download_mbps)
        require_number("rtt_ms", self.rtt_ms)


@dataclass(frozen=True)
class NetworkTime:
    """The parts of the network delay, in seconds."""

    upload_s: float
    download_s: float
    rtt_s: float

    @property
    def total_s(self) -> float:
        return self.upload_s + self.download_s + self.rtt_s


def transfer_time_s(size_mb: float, throughput_mbps: float) -> float:
    """Return the seconds needed to send ``size_mb``, excluding RTT."""
    require_number("size_mb", size_mb, allow_zero=True)
    require_number("throughput_mbps", throughput_mbps)
    return size_mb * BITS_PER_BYTE / throughput_mbps


def network_time(input_mb: float, output_mb: float, conditions: NetworkConditions) -> NetworkTime:
    """Return the network delay of one offloaded task, with RTT counted once."""
    return NetworkTime(
        upload_s=transfer_time_s(input_mb, conditions.upload_mbps),
        download_s=transfer_time_s(output_mb, conditions.download_mbps),
        rtt_s=conditions.rtt_ms / MS_PER_S,
    )


def measured_conditions(
    trace: pd.DataFrame, position: int, tool: str = "speedtest"
) -> NetworkConditions | None:
    """Return what was measured during the cycle at row ``position``.

    Returns None if that cycle has no successful throughput test. This is the
    case for about 80% of cycles, because tests only run every fifth cycle.
    """
    _check_request(trace, position, tool)
    row = trace.iloc[position]
    return _conditions_or_none(row[f"{tool}_ul_mbps"], row[f"{tool}_dl_mbps"], row["rtt_ms"])


def observed_conditions(
    trace: pd.DataFrame,
    position: int,
    tool: str = "speedtest",
    max_age_s: float = DEFAULT_MAX_AGE_S,
) -> NetworkConditions | None:
    """Return what was known at the START of the cycle at row ``position``.

    Throughput is the last usable result from an earlier cycle. RTT comes from
    the previous cycle, because a cycle's own ping is only finished after the
    cycle has begun. Returns None if any part is missing or if the throughput is
    older than ``max_age_s``. Preprocessing has already blanked values above its
    own age limit, so a larger limit here cannot bring those back.
    """
    _check_request(trace, position, tool)
    require_number("max_age_s", max_age_s)
    if position == 0:
        return None

    row, previous = trace.iloc[position], trace.iloc[position - 1]
    # If rows were filtered out, the row above may be from long ago or from
    # another run. Its RTT is then not "the previous cycle's RTT".
    if previous["run_id"] != row["run_id"] or previous["cycle"] != row["cycle"] - 1:
        return None

    for direction in ("ul", "dl"):
        age = row[f"{tool}_{direction}_mbps_prev_age_s"]
        # Written as "not (valid)" so that a missing age (NaN) is also rejected.
        if not (0 <= age <= max_age_s):
            return None
    return _conditions_or_none(
        row[f"{tool}_ul_mbps_prev"], row[f"{tool}_dl_mbps_prev"], previous["rtt_ms"]
    )


def _check_request(trace: pd.DataFrame, position: int, tool: str) -> None:
    if tool not in THROUGHPUT_TOOLS:
        raise ValueError(f"tool must be one of {THROUGHPUT_TOOLS}, got {tool!r}")
    # pandas would read -1 as "last row", which would silently return wrong data.
    if not 0 <= position < len(trace):
        raise IndexError(f"position {position} is outside the trace (0 to {len(trace) - 1})")


def _conditions_or_none(
    upload_mbps: float, download_mbps: float, rtt_ms: float
) -> NetworkConditions | None:
    """Build conditions, or None if a value is missing or a suspect zero."""
    # A comparison with NaN is False, so this covers both cases.
    if not (upload_mbps > 0 and download_mbps > 0 and rtt_ms > 0):
        return None
    return NetworkConditions(float(upload_mbps), float(download_mbps), float(rtt_ms))
