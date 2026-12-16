"""Queueing simulator for binary computation offloading.

One device, one LEO satellite link and one terrestrial edge server are modelled
as four independent resources: local CPU, uplink, edge CPU and downlink. Each
serves one task at a time, first come first served, without interruption. The
satellite only carries data; it never computes.

    Local:   arrival -> [local CPU] -> done
    Remote:  arrival -> [uplink] -> RTT/2 -> [edge CPU] -> RTT/2 -> [downlink] -> done

How it works
------------
Tasks are placed in arrival order and queues are first come first served, so a
later task can never change what happens to an earlier one. Each stage of a task
then follows directly from two equations:

    start = max(time the task joins the queue, time the resource becomes free)
    end   = start + service time

No event queue is needed. Results are identical to the earlier event-driven
version (git tag ``phase-3a-event-simulator``), except that the older version let
tasks overtake each other after a sudden RTT drop. Here, they cannot (see below).

The RTT halves are travel time. They delay the task but occupy NO resource, so
the link can already serve the next task. Data arrives in the order in which it
was sent: if the RTT suddenly drops, a later task waits for the earlier one
instead of overtaking it.

Assumptions
-----------
* A service's duration is fixed when it starts, using the conditions then.
* Queues are unlimited, and late tasks continue to run.
* The device knows the current state of the edge server, which serves nobody else.
* The run stops at the horizon. Services ending exactly then count as completed,
  nothing new starts then, and all other tasks are reported as unfinished.
* Tasks arriving at the same moment are placed in order of task id. Each one
  sees the queues left by the previous one.

Information leakage
-------------------
A task's whole future is calculated as soon as it is placed. These planned times
are hidden: ``_observe`` reports only what has happened by the current time.

Usage
-----
    observation = simulator.reset()
    while observation is not None:
        observation = simulator.step(action)   # 0 = local, 1 = offload
    result = simulator.result()
"""

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import inf
from numbers import Integral
from typing import NamedTuple

from src.environment.compute_model import (
    ComputeConfig,
    local_execution_time_s,
    remote_execution_time_s,
)
from src.environment.network_model import MS_PER_S, NetworkConditions, transfer_time_s
from src.environment.network_trace import NetworkObservation, NetworkTrace, TraceCoverageError
from src.environment.task_generator import Task
from src.environment.task_lifecycle import (
    ROUTE_STAGES,
    ResourceName,
    Route,
    StageTimes,
    TaskRecord,
)
from src.environment.workload import Arrival
from src.utils.validation import require_number


@dataclass(frozen=True)
class ResourceObservation:
    """Load of one resource at decision time.

    ``backlog`` is all remaining work, including the rest of the active task:
    SECONDS for the two CPUs, whose speed is known, and MEGABYTES for the two
    links. Link backlog is not given in seconds, because converting it would
    require the hidden realized throughput.
    """

    busy: bool
    queue_length: int  # waiting tasks, not counting the active one
    backlog: float


@dataclass(frozen=True)
class Observation:
    """Everything a policy may use to place the current task."""

    time_s: float
    task_id: int
    task: Task
    local_cpu: ResourceObservation
    uplink: ResourceObservation
    edge_cpu: ResourceObservation
    downlink: ResourceObservation
    network: NetworkObservation


@dataclass(frozen=True)
class SimulationResult:
    """The outcome of one episode, including all unfinished tasks."""

    horizon_s: float
    records: tuple[TaskRecord, ...]


class _Job(NamedTuple):
    """One planned use of a resource. Hidden from policies."""

    queued_s: float
    start_s: float
    end_s: float
    work: float  # in the unit of ResourceObservation.backlog


class OffloadingSimulator:
    """Simulates one episode inside a single measurement run."""

    def __init__(
        self,
        workload: Sequence[Arrival],
        network: NetworkTrace,
        compute: ComputeConfig,
        horizon_s: float,
        start_s: float = 0.0,
    ) -> None:
        """``start_s`` is the position in the trace where the episode begins."""
        require_number("horizon_s", horizon_s)
        require_number("start_s", start_s, allow_zero=True)
        _validate_workload(workload, horizon_s)
        # Checked up front, so an episode never reaches a gap half-way through.
        network.require_coverage(start_s, horizon_s)
        self._workload = sorted(workload, key=lambda a: (a.arrival_s, a.task_id))
        self._network = network
        self._compute = compute
        self._horizon_s = horizon_s
        self._start_s = start_s
        self._records: list[TaskRecord] | None = None

    def reset(self) -> Observation | None:
        """Start from empty queues. Returns the first decision, or None if no tasks."""
        self._records = [TaskRecord(a.task_id, a.arrival_s, a.task) for a in self._workload]
        self._next = 0  # index of the task waiting for a decision
        self._jobs: dict[ResourceName, deque[_Job]] = {name: deque() for name in ResourceName}
        self._free_s = dict.fromkeys(ResourceName, 0.0)
        self._last_queued_s = dict.fromkeys(ResourceName, 0.0)
        return self._observe()

    def step(self, action: int) -> Observation | None:
        """Apply the decision for the current task and move on to the next arrival.

        Returns None when no decisions are left.
        """
        if self._records is None:
            raise RuntimeError("Call reset() before step()")
        if self._next >= len(self._records):
            raise RuntimeError("The episode is over; call reset() to start again")
        if isinstance(action, bool) or not isinstance(action, Integral) or action not in (0, 1):
            raise ValueError(f"action must be 0 (local) or 1 (offload), got {action!r}")

        record = self._records[self._next]
        record.route = Route(int(action))
        self._place(record)
        self._next += 1
        return self._observe()

    def last_placed(self) -> TaskRecord:
        """The task placed by the latest step, INCLUDING its planned times.

        For training rewards only. A policy must never see this.
        """
        if not self._records or self._next == 0:
            raise RuntimeError("No task has been placed yet")
        return self._records[self._next - 1]

    def run(self, policy: Callable[[Observation], int]) -> SimulationResult:
        """Run a whole episode with ``policy`` making every decision."""
        observation = self.reset()
        while observation is not None:
            observation = self.step(policy(observation))
        return self.result()

    def result(self) -> SimulationResult:
        """Return the outcome. Only available once the episode is over."""
        if self._records is None or self._next < len(self._records):
            raise RuntimeError("The episode has not finished yet")
        return SimulationResult(self._horizon_s, tuple(self._records))

    # --- Queueing model ---------------------------------------------------

    def _place(self, record: TaskRecord) -> None:
        """Work out every stage of a task, stopping at the horizon."""
        ready_s = record.arrival_s
        for name in ROUTE_STAGES[record.route]:
            # Delivery is in order: never join a queue before an earlier task did.
            queued_s = max(ready_s, self._last_queued_s[name])
            self._last_queued_s[name] = queued_s
            if queued_s > self._horizon_s:
                return
            stage = record.stages[name] = StageTimes(queued_s)
            work = self._work(name, record.task)

            start_s = max(queued_s, self._free_s[name])
            if start_s >= self._horizon_s:
                self._jobs[name].append(_Job(queued_s, inf, inf, work))
                return
            end_s = start_s + self._service_time_s(name, record.task, start_s)
            stage.started_s = start_s
            self._free_s[name] = end_s
            self._jobs[name].append(_Job(queued_s, start_s, end_s, work))
            if end_s > self._horizon_s:
                return
            stage.ended_s = end_s
            if name in (ResourceName.UPLINK, ResourceName.EDGE_CPU):
                ready_s = end_s + self._conditions_at(end_s).rtt_ms / MS_PER_S / 2

    def _service_time_s(self, name: ResourceName, task: Task, start_s: float) -> float:
        """Reuse the Phase 2 equations for a service starting at ``start_s``."""
        if name is ResourceName.LOCAL_CPU:
            return local_execution_time_s(task.cpu_cycles, self._compute)
        if name is ResourceName.EDGE_CPU:
            return remote_execution_time_s(task.cpu_cycles, self._compute)
        if name is ResourceName.UPLINK:
            return transfer_time_s(task.input_mb, self._conditions_at(start_s).upload_mbps)
        return transfer_time_s(task.output_mb, self._conditions_at(start_s).download_mbps)

    def _conditions_at(self, time_s: float) -> NetworkConditions:
        conditions = self._network.realized(self._start_s + time_s)
        if conditions is None:  # ruled out by the coverage check in __init__
            raise TraceCoverageError(f"No realized network conditions at {time_s} s")
        return conditions

    def _work(self, name: ResourceName, task: Task) -> float:
        """Size of a task in the unit of that resource's backlog."""
        if name is ResourceName.UPLINK:
            return task.input_mb
        if name is ResourceName.DOWNLINK:
            return task.output_mb
        if name is ResourceName.LOCAL_CPU:
            return local_execution_time_s(task.cpu_cycles, self._compute)
        return remote_execution_time_s(task.cpu_cycles, self._compute)

    # --- Decision interface -----------------------------------------------

    def _observe(self) -> Observation | None:
        if self._next >= len(self._records):
            return None
        # Only causal information may be added here: no realized conditions,
        # planned times or future arrivals.
        record = self._records[self._next]
        now_s = record.arrival_s
        return Observation(
            time_s=now_s,
            task_id=record.task_id,
            task=record.task,
            local_cpu=self._observe_resource(ResourceName.LOCAL_CPU, now_s),
            uplink=self._observe_resource(ResourceName.UPLINK, now_s),
            edge_cpu=self._observe_resource(ResourceName.EDGE_CPU, now_s),
            downlink=self._observe_resource(ResourceName.DOWNLINK, now_s),
            network=self._network.observed(self._start_s + now_s),
        )

    def _observe_resource(self, name: ResourceName, now_s: float) -> ResourceObservation:
        jobs = self._jobs[name]
        while jobs and jobs[0].end_s <= now_s:
            jobs.popleft()

        busy, waiting, backlog = False, 0, 0.0
        for job in jobs:
            if job.queued_s > now_s:
                break  # this job and all later ones have not reached the queue yet
            if job.start_s <= now_s:
                busy = True
                # The device can see how far the active task has progressed so far.
                backlog += job.work * (job.end_s - now_s) / (job.end_s - job.start_s)
            else:
                waiting += 1
                backlog += job.work
        return ResourceObservation(busy, waiting, backlog)


def _validate_workload(workload: Sequence[Arrival], horizon_s: float) -> None:
    ids = [arrival.task_id for arrival in workload]
    if len(set(ids)) != len(ids):
        raise ValueError("Task ids must be unique")
    late = [a.task_id for a in workload if a.arrival_s >= horizon_s]
    if late:
        raise ValueError(f"Tasks must arrive before the horizon; too late: {late[:3]}")
