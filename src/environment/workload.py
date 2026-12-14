"""Synthetic workload: when tasks arrive, and what each task contains.

EVERYTHING here is synthetic. The Starlink dataset holds network measurements
only. It has no tasks, arrival times, deadlines or CPU capacities.

Arrivals follow a Poisson process: the gaps between tasks are random,
independent and exponentially distributed. This is a common simple model for
unrelated events, not something observed in the data.

A workload is generated completely before the simulation starts. Decisions
therefore cannot influence it, and every policy can face exactly the same tasks.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from src.environment.task_generator import Task, TaskConfig, generate_task
from src.utils.validation import require_number

# Arrival rates in tasks per second. These are EXPLORATORY load levels, chosen
# relative to the simulated default capacities. They are NOT measured or
# realistic application arrival rates. With the default settings and Speedtest
# throughput, the local CPU can serve about 1.3 tasks/s and the uplink about 2.0.
EXPLORATORY_ARRIVAL_RATES = {"low": 0.5, "medium": 1.5, "high": 2.5}


@dataclass(frozen=True)
class Arrival:
    """One task together with its arrival time, counted from episode start."""

    task_id: int
    arrival_s: float
    task: Task

    def __post_init__(self) -> None:
        require_number("arrival_s", self.arrival_s, allow_zero=True)


def generate_workload(
    arrival_rate_per_s: float,
    horizon_s: float,
    seed: int | Sequence[int],
    task_config: TaskConfig = TaskConfig(),
) -> tuple[Arrival, ...]:
    """Generate all arrivals in [0, horizon_s). May be empty at very low rates.

    Arrival times and task contents use separate random streams. With the same
    seed, task number 5 is therefore the same task at every arrival rate, so
    load scenarios differ only in how closely the tasks follow each other.
    """
    require_number("arrival_rate_per_s", arrival_rate_per_s)
    require_number("horizon_s", horizon_s)
    if seed is None:
        raise ValueError("A seed is required, so that workloads are reproducible")

    arrival_seed, task_seed = np.random.SeedSequence(seed).spawn(2)
    arrival_rng = np.random.default_rng(arrival_seed)
    task_rng = np.random.default_rng(task_seed)

    arrivals = []
    time_s = float(arrival_rng.exponential(1 / arrival_rate_per_s))
    while time_s < horizon_s:
        arrivals.append(Arrival(len(arrivals), time_s, generate_task(task_rng, task_config)))
        time_s += float(arrival_rng.exponential(1 / arrival_rate_per_s))
    return tuple(arrivals)
