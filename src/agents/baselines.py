"""Baseline policies. Each takes an Observation and returns 0 (local) or 1 (offload).

* ``local_only`` and ``remote_only`` are fixed reference points.
* ``FasterRoutePolicy(queue_aware=False)`` compares the two routes as if the
  system were empty. It shows what ignoring queues costs.
* ``FasterRoutePolicy(queue_aware=True)`` also counts the work already waiting.
  It is the main reference for PPO. It picks the fastest route for the CURRENT
  task but ignores how that choice delays later tasks, so it is not the best
  possible rule: a rule that accounts for later tasks may do better.

What the rules use
------------------
All policies, PPO included, receive the same causal ``Observation`` and never
see realized network conditions. The faster-route rules use only part of it:

* queue-blind: task input and output size, CPU cycles, and the known upload,
  download and RTT values;
* queue-aware: the same, plus the local CPU, uplink and edge CPU backlogs.

They do not use the deadline, queue lengths, the downlink backlog or the age
of the measurements. If the network state is unknown they run the task locally.
``local_only`` and ``remote_only`` use nothing at all.
"""

from dataclasses import dataclass

from src.environment.compute_model import (
    ComputeConfig,
    local_execution_time_s,
    remote_execution_time_s,
)
from src.environment.network_model import NetworkConditions, network_time, transfer_time_s
from src.environment.simulator import Observation
from src.environment.task_lifecycle import Route


@dataclass(frozen=True)
class RouteEstimate:
    """Expected times in seconds, based only on what the device knows."""

    local_wait_s: float
    local_run_s: float
    remote_wait_s: float
    remote_run_s: float


def estimate_routes(observation: Observation, compute: ComputeConfig) -> RouteEstimate | None:
    """Estimate both routes, or return None if the network state is unknown."""
    known = observation.network
    if not known.valid:
        return None
    task = observation.task
    network = network_time(
        task.input_mb,
        task.output_mb,
        NetworkConditions(known.upload_mbps, known.download_mbps, known.rtt_ms),
    )
    uplink_wait_s = transfer_time_s(observation.uplink.backlog, known.upload_mbps)
    # The edge keeps working while this task waits for, and uses, the uplink.
    # Tasks still on their way to the edge, and the downlink queue, are ignored:
    # both resources are far from being a bottleneck with the default settings.
    edge_wait_s = max(0.0, observation.edge_cpu.backlog - uplink_wait_s - network.upload_s)
    return RouteEstimate(
        local_wait_s=observation.local_cpu.backlog,
        local_run_s=local_execution_time_s(task.cpu_cycles, compute),
        remote_wait_s=uplink_wait_s + edge_wait_s,
        remote_run_s=network.total_s + remote_execution_time_s(task.cpu_cycles, compute),
    )


def local_only(observation: Observation) -> int:
    return int(Route.LOCAL)


def remote_only(observation: Observation) -> int:
    return int(Route.REMOTE)


@dataclass(frozen=True)
class FasterRoutePolicy:
    """Choose the route with the shorter estimated time for the current task.

    Ties go to local execution. If the network state is unknown, the task also
    runs locally, because the offloading time cannot be estimated.
    """

    compute: ComputeConfig
    queue_aware: bool = True

    def __call__(self, observation: Observation) -> int:
        estimate = estimate_routes(observation, self.compute)
        if estimate is None:
            return int(Route.LOCAL)
        local_s, remote_s = estimate.local_run_s, estimate.remote_run_s
        if self.queue_aware:
            local_s += estimate.local_wait_s
            remote_s += estimate.remote_wait_s
        return int(Route.REMOTE if remote_s < local_s else Route.LOCAL)
