"""Compute model: how long does a task take to execute, locally or remotely?

    execution time [s] = task demand [CPU cycles] / CPU capacity [cycles per second]

1 GHz is 1e9 cycles per second. "Remote" is a terrestrial edge server reached
over the satellite link. The satellite itself never computes anything.

Assumptions (simulated, NOT measured in the Starlink dataset):
* Capacity is the constant rate available to one task. For the server it is the
  share given to this device, not the speed of the whole machine.
* A task needs the same number of cycles on both machines, so differences in
  processor architecture are ignored.
* Waiting in a queue is not included. These are pure execution times.
"""

from dataclasses import dataclass

from src.utils.validation import require_number

CYCLES_PER_GHZ_SECOND = 1e9


@dataclass(frozen=True)
class ComputeConfig:
    """CPU capacities in GHz. The defaults are illustrative assumptions."""

    local_cpu_ghz: float = 1.5
    remote_cpu_ghz: float = 12.0

    def __post_init__(self) -> None:
        require_number("local_cpu_ghz", self.local_cpu_ghz)
        require_number("remote_cpu_ghz", self.remote_cpu_ghz)


def execution_time_s(cpu_cycles: float, cpu_ghz: float) -> float:
    """Return the seconds needed to execute ``cpu_cycles`` at ``cpu_ghz``."""
    require_number("cpu_cycles", cpu_cycles)
    require_number("cpu_ghz", cpu_ghz)
    return cpu_cycles / (cpu_ghz * CYCLES_PER_GHZ_SECOND)


def local_execution_time_s(cpu_cycles: float, config: ComputeConfig) -> float:
    """Return the execution time on the device."""
    return execution_time_s(cpu_cycles, config.local_cpu_ghz)


def remote_execution_time_s(cpu_cycles: float, config: ComputeConfig) -> float:
    """Return the execution time on the edge server, WITHOUT network time."""
    return execution_time_s(cpu_cycles, config.remote_cpu_ghz)
