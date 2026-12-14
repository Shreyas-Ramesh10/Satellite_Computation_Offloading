"""Task generator: random computation tasks for the simulation.

Tasks are entirely SIMULATED. The Starlink dataset has no information about
computing tasks, so every range below is an assumption that can be changed.

CPU demand is linked to input size, because more data usually means more work:

    CPU cycles = input size [MB] * 8e6 [bits per MB] * cycles per bit

"Cycles per bit" describes how compute-heavy a task is. A low value suits local
execution (much data, little work); a high value suits offloading.

Deadlines are drawn independently of the other values. Some tasks may therefore
be impossible to finish in time anywhere. This is deliberate: adjusting the
deadline to the available hardware would hide overload from the results.
"""

from dataclasses import dataclass, fields

import numpy as np

from src.utils.validation import require_number

BITS_PER_MB = 8e6


@dataclass(frozen=True)
class Task:
    """One unit of work that is either run locally or offloaded, never split."""

    input_mb: float    # data to upload if offloaded (1 MB = 1e6 bytes)
    output_mb: float   # result to download if offloaded
    cpu_cycles: float  # total CPU cycles required
    deadline_s: float  # maximum allowed completion time, from task arrival

    def __post_init__(self) -> None:
        require_number("input_mb", self.input_mb)
        require_number("output_mb", self.output_mb, allow_zero=True)
        require_number("cpu_cycles", self.cpu_cycles)
        require_number("deadline_s", self.deadline_s)


@dataclass(frozen=True)
class TaskConfig:
    """(low, high) ranges for uniform sampling. Use low == high for a constant."""

    input_mb: tuple[float, float] = (0.5, 5.0)
    output_mb: tuple[float, float] = (0.01, 0.5)
    cycles_per_bit: tuple[float, float] = (5.0, 100.0)
    deadline_s: tuple[float, float] = (0.5, 2.0)

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if not isinstance(value, (tuple, list)) or len(value) != 2:
                raise ValueError(f"{field.name} must be a (low, high) pair, got {value!r}")
            low, high = value
            # Only the output may be zero: a task can return (almost) nothing.
            allow_zero = field.name == "output_mb"
            require_number(f"{field.name} low", low, allow_zero=allow_zero)
            require_number(f"{field.name} high", high, allow_zero=allow_zero)
            if low > high:
                raise ValueError(f"{field.name}: low ({low}) is greater than high ({high})")


def generate_task(rng: np.random.Generator, config: TaskConfig = TaskConfig()) -> Task:
    """Draw one random task.

    The caller supplies the random generator, e.g. ``np.random.default_rng(42)``.
    The same seed gives the same tasks, so policies can later be compared fairly
    on identical workloads.
    """
    input_mb = float(rng.uniform(*config.input_mb))
    cycles_per_bit = float(rng.uniform(*config.cycles_per_bit))
    return Task(
        input_mb=input_mb,
        output_mb=float(rng.uniform(*config.output_mb)),
        cpu_cycles=input_mb * BITS_PER_MB * cycles_per_bit,
        deadline_s=float(rng.uniform(*config.deadline_s)),
    )
