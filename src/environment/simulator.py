"""Discrete-event simulator for binary computation offloading.

One device, one LEO satellite link and one terrestrial edge server are modelled
as four independent resources: local CPU, uplink, edge CPU and downlink. Each
serves one task at a time, first come first served, without interruption. The
satellite only carries data; it never computes.

    Local:   arrival -> [local CPU] -> done
    Remote:  arrival -> [uplink] -> RTT/2 -> [edge CPU] -> RTT/2 -> [downlink] -> done

The RTT halves are travel time. They delay the task but occupy NO resource, so
the link can already serve the next task. With empty queues and constant network
conditions, the remote time equals the Phase 2 formula, with RTT counted once.

Event order
-----------
The clock jumps from event to event. At each point in time:

1. Finished services release their resources.
2. Tasks move on to their next queue, then idle resources start serving.
   Steps 1-2 repeat until nothing is left to do at this time.
3. ONE arriving task is presented for a decision, queued, and started if its
   resource is idle. Steps 1-3 repeat for other arrivals at the same time, so
   each one sees the queues left by the previous one.

Remaining ties are broken by task id. Waiting tasks always go before a new
arrival, because step 2 comes before step 3.

Assumptions
-----------
* A service's duration is fixed when it starts, using the conditions then.
* Queues are unlimited, and late tasks continue to run.
* The device knows the current state of the edge server, which serves nobody else.
* The run stops at the horizon. Services ending exactly then count as completed;
  all other tasks are kept and reported as unfinished.

Usage
-----
    observation = simulator.reset()
    while observation is not None:
        observation = simulator.step(action)   # 0 = local, 1 = offload
    result = simulator.result()
"""

import heapq
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import IntEnum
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
    ResourceName,
    Route,
    StageTimes,
    TaskRecord,
    TaskState,
)
from src.environment.workload import Arrival
from src.utils.validation import require_number

QUEUED_STATE = {
    ResourceName.LOCAL_CPU: TaskState.LOCAL_QUEUED,
    ResourceName.UPLINK: TaskState.UPLOAD_QUEUED,
    ResourceName.EDGE_CPU: TaskState.EDGE_QUEUED,
    ResourceName.DOWNLINK: TaskState.DOWNLOAD_QUEUED,
}
SERVING_STATE = {
    ResourceName.LOCAL_CPU: TaskState.LOCAL_EXECUTING,
    ResourceName.UPLINK: TaskState.UPLOADING,
    ResourceName.EDGE_CPU: TaskState.EDGE_EXECUTING,
    ResourceName.DOWNLINK: TaskState.DOWNLOADING,
}


class EventKind(IntEnum):
    """Lower values are processed first at the same timestamp."""

    SERVICE_END = 0
    QUEUE_ENTRY = 1  # a travelling task reaches the queue of its next resource
    ARRIVAL = 2


class Event(NamedTuple):
    """Sorted by time, kind and task id. A task has at most one pending event,
    so these three always decide and ``resource`` is never compared."""

    time_s: float
    kind: EventKind
    task_id: int
    resource: ResourceName | None = None


class ServiceInterval(NamedTuple):
    """A period in which a resource was busy with one task."""

    task_id: int
    start_s: float
    end_s: float
    finished: bool  # False if cut off by the horizon


class Resource:
    """A single server with a first-come-first-served queue."""

    def __init__(self, name: ResourceName) -> None:
        self.name = name
        self.queue: deque[TaskRecord] = deque()
        self.active: TaskRecord | None = None
        self.active_start_s = 0.0
        self.active_end_s = 0.0
        self.log: list[ServiceInterval] = []

    @property
    def is_busy(self) -> bool:
        return self.active is not None

    def enqueue(self, record: TaskRecord, time_s: float) -> None:
        record.stages[self.name] = StageTimes(queued_s=time_s)
        self.queue.append(record)

    def start_next(self, time_s: float, duration_s: float) -> TaskRecord:
        """Start serving the task that has waited longest."""
        if self.is_busy:
            raise RuntimeError(f"{self.name.value} cannot serve two tasks at once")
        self.active = self.queue.popleft()
        self.active_start_s, self.active_end_s = time_s, time_s + duration_s
        self.active.stages[self.name].started_s = time_s
        return self.active

    def finish(self, time_s: float) -> TaskRecord:
        """Release the resource and return the task it was serving."""
        record = self.active
        record.stages[self.name].ended_s = time_s
        self.log.append(ServiceInterval(record.task_id, self.active_start_s, time_s, True))
        self.active = None
        return record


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
    tasks_travelling_to_edge: int
    tasks_travelling_to_device: int
    network: NetworkObservation


@dataclass(frozen=True)
class SimulationResult:
    """The outcome of one episode, including all unfinished tasks."""

    horizon_s: float
    records: tuple[TaskRecord, ...]
    service_log: dict[ResourceName, tuple[ServiceInterval, ...]]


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
        self._workload = tuple(workload)
        self._network = network
        self._compute = compute
        self._horizon_s = horizon_s
        self._start_s = start_s
        self._started = False

    def reset(self) -> Observation | None:
        """Start from empty queues. Returns the first decision, or None if no tasks."""
        self._started = True
        self._finished = False
        self._now = 0.0
        self._awaiting: TaskRecord | None = None
        self._resources = {name: Resource(name) for name in ResourceName}
        self._travelling = {ResourceName.EDGE_CPU: 0, ResourceName.DOWNLINK: 0}
        self._records = {
            a.task_id: TaskRecord(a.task_id, a.arrival_s, a.task) for a in self._workload
        }
        self._events = [Event(a.arrival_s, EventKind.ARRIVAL, a.task_id) for a in self._workload]
        heapq.heapify(self._events)
        return self._advance()

    def step(self, action: int) -> Observation | None:
        """Apply the decision for the current task, then run to the next arrival.

        Returns None when the horizon has been reached.
        """
        if not self._started:
            raise RuntimeError("Call reset() before step()")
        if self._awaiting is None:
            raise RuntimeError("The episode is over; call reset() to start again")
        if isinstance(action, bool) or not isinstance(action, Integral) or action not in (0, 1):
            raise ValueError(f"action must be 0 (local) or 1 (offload), got {action!r}")

        record, self._awaiting = self._awaiting, None
        record.route = Route(int(action))
        first = ResourceName.LOCAL_CPU if record.route is Route.LOCAL else ResourceName.UPLINK
        record.transition(QUEUED_STATE[first], self._now)
        self._resources[first].enqueue(record, self._now)
        self._start_idle_resources()
        return self._advance()

    def run(self, policy: Callable[[Observation], int]) -> SimulationResult:
        """Run a whole episode with ``policy`` making every decision."""
        observation = self.reset()
        while observation is not None:
            observation = self.step(policy(observation))
        return self.result()

    def result(self) -> SimulationResult:
        """Return the outcome. Only available once the episode is over."""
        if not self._started or not self._finished:
            raise RuntimeError("The episode has not finished yet")
        return SimulationResult(
            horizon_s=self._horizon_s,
            records=tuple(self._records.values()),
            service_log={name: tuple(r.log) for name, r in self._resources.items()},
        )

    # --- Event loop -------------------------------------------------------

    def _advance(self) -> Observation | None:
        """Process events until a decision is needed or the horizon is reached."""
        while self._events and self._events[0].time_s <= self._horizon_s:
            event = heapq.heappop(self._events)
            self._now = event.time_s
            if event.kind is EventKind.ARRIVAL:
                self._awaiting = self._records[event.task_id]
                return self._observe()

            if event.kind is EventKind.SERVICE_END:
                self._end_service(self._resources[event.resource])
            else:
                self._enter_queue(event)
            # Start resources only after ALL completions and queue entries at
            # this instant, so the starting order cannot depend on their order.
            if not self._more_internal_events_now():
                self._start_idle_resources()

        self._stop_at_horizon()
        return None

    def _more_internal_events_now(self) -> bool:
        return (
            bool(self._events)
            and self._events[0].time_s == self._now
            and self._events[0].kind is not EventKind.ARRIVAL
        )

    def _end_service(self, resource: Resource) -> None:
        record = resource.finish(self._now)
        if resource.name is ResourceName.UPLINK:
            # The state stays UPLOADING until the data arrives at the server.
            self._send(record, ResourceName.EDGE_CPU)
        elif resource.name is ResourceName.EDGE_CPU:
            record.transition(TaskState.DOWNLOAD_QUEUED, self._now)
            self._send(record, ResourceName.DOWNLINK)
        else:
            record.transition(TaskState.COMPLETED, self._now)

    def _send(self, record: TaskRecord, target: ResourceName) -> None:
        """Let a task travel for half an RTT without occupying any resource."""
        half_rtt_s = self._conditions_now().rtt_ms / MS_PER_S / 2
        self._travelling[target] += 1
        heapq.heappush(
            self._events,
            Event(self._now + half_rtt_s, EventKind.QUEUE_ENTRY, record.task_id, target),
        )

    def _enter_queue(self, event: Event) -> None:
        record = self._records[event.task_id]
        self._travelling[event.resource] -= 1
        if event.resource is ResourceName.EDGE_CPU:
            record.transition(TaskState.EDGE_QUEUED, self._now)
        self._resources[event.resource].enqueue(record, self._now)

    def _start_idle_resources(self) -> None:
        if self._now >= self._horizon_s:
            return  # nothing new begins at the moment the episode stops
        for resource in self._resources.values():
            if resource.is_busy or not resource.queue:
                continue
            duration_s = self._service_time_s(resource.name, resource.queue[0].task)
            record = resource.start_next(self._now, duration_s)
            record.transition(SERVING_STATE[resource.name], self._now)
            heapq.heappush(
                self._events,
                Event(
                    resource.active_end_s, EventKind.SERVICE_END, record.task_id, resource.name
                ),
            )

    def _service_time_s(self, name: ResourceName, task: Task) -> float:
        """Reuse the Phase 2 equations for a service starting now."""
        if name is ResourceName.LOCAL_CPU:
            return local_execution_time_s(task.cpu_cycles, self._compute)
        if name is ResourceName.EDGE_CPU:
            return remote_execution_time_s(task.cpu_cycles, self._compute)
        if name is ResourceName.UPLINK:
            return transfer_time_s(task.input_mb, self._conditions_now().upload_mbps)
        return transfer_time_s(task.output_mb, self._conditions_now().download_mbps)

    def _conditions_now(self) -> NetworkConditions:
        conditions = self._network.realized(self._start_s + self._now)
        if conditions is None:  # ruled out by the coverage check in __init__
            raise TraceCoverageError(f"No realized network conditions at {self._now} s")
        return conditions

    def _stop_at_horizon(self) -> None:
        self._now = self._horizon_s
        self._finished = True
        for resource in self._resources.values():
            if resource.is_busy:
                resource.log.append(ServiceInterval(
                    resource.active.task_id, resource.active_start_s, self._horizon_s, False
                ))

    # --- Decision interface -----------------------------------------------

    def _observe(self) -> Observation:
        # Only causal information may be added here: no realized conditions,
        # planned end times or future arrivals.
        return Observation(
            time_s=self._now,
            task_id=self._awaiting.task_id,
            task=self._awaiting.task,
            local_cpu=self._observe_resource(ResourceName.LOCAL_CPU),
            uplink=self._observe_resource(ResourceName.UPLINK),
            edge_cpu=self._observe_resource(ResourceName.EDGE_CPU),
            downlink=self._observe_resource(ResourceName.DOWNLINK),
            tasks_travelling_to_edge=self._travelling[ResourceName.EDGE_CPU],
            tasks_travelling_to_device=self._travelling[ResourceName.DOWNLINK],
            network=self._network.observed(self._start_s + self._now),
        )

    def _observe_resource(self, name: ResourceName) -> ResourceObservation:
        resource = self._resources[name]
        backlog = sum(self._work(name, record.task) for record in resource.queue)
        if resource.is_busy:
            # The device can see how far the active task has progressed so far.
            duration_s = resource.active_end_s - resource.active_start_s
            remaining = (resource.active_end_s - self._now) / duration_s
            backlog += self._work(name, resource.active.task) * remaining
        return ResourceObservation(resource.is_busy, len(resource.queue), float(backlog))

    def _work(self, name: ResourceName, task: Task) -> float:
        """Size of a task in the unit of that resource's backlog."""
        if name is ResourceName.UPLINK:
            return task.input_mb
        if name is ResourceName.DOWNLINK:
            return task.output_mb
        return self._service_time_s(name, task)


def _validate_workload(workload: Sequence[Arrival], horizon_s: float) -> None:
    ids = [arrival.task_id for arrival in workload]
    if len(set(ids)) != len(ids):
        raise ValueError("Task ids must be unique")
    late = [a.task_id for a in workload if a.arrival_s >= horizon_s]
    if late:
        raise ValueError(f"Tasks must arrive before the horizon; too late: {late[:3]}")
