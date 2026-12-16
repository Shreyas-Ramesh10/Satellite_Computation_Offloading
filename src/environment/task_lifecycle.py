"""Routes, resources, and the timing record kept for each task.

A task's progress is fully described by when it queued, started and ended at
each resource, so no separate state machine is needed:

    Local route:   LOCAL_CPU
    Remote route:  UPLINK -> EDGE_CPU -> DOWNLINK
"""

from dataclasses import dataclass, field
from enum import Enum, IntEnum

from src.environment.task_generator import Task


class Route(IntEnum):
    """The binary action."""

    LOCAL = 0
    REMOTE = 1


class ResourceName(Enum):
    LOCAL_CPU = "local_cpu"
    UPLINK = "uplink"
    EDGE_CPU = "edge_cpu"
    DOWNLINK = "downlink"


ROUTE_STAGES = {
    Route.LOCAL: (ResourceName.LOCAL_CPU,),
    Route.REMOTE: (ResourceName.UPLINK, ResourceName.EDGE_CPU, ResourceName.DOWNLINK),
}


@dataclass
class StageTimes:
    """When a task used one resource. None means "not before the horizon"."""

    queued_s: float
    started_s: float | None = None
    ended_s: float | None = None

    @property
    def waiting_s(self) -> float | None:
        return None if self.started_s is None else self.started_s - self.queued_s

    @property
    def service_s(self) -> float | None:
        return None if self.ended_s is None else self.ended_s - self.started_s


@dataclass
class TaskRecord:
    """Everything that happened to one task. Times count from episode start."""

    task_id: int
    arrival_s: float
    task: Task
    route: Route | None = None
    stages: dict[ResourceName, StageTimes] = field(default_factory=dict)

    @property
    def completed_s(self) -> float | None:
        if self.route is None:
            return None
        last_stage = self.stages.get(ROUTE_STAGES[self.route][-1])
        return None if last_stage is None else last_stage.ended_s

    @property
    def latency_s(self) -> float | None:
        """End-to-end time from arrival, or None if the task is unfinished."""
        return None if self.completed_s is None else self.completed_s - self.arrival_s

    @property
    def status(self) -> str:
        """Where the task was at the horizon, e.g. "completed" or "uplink_queued"."""
        if self.completed_s is not None:
            return "completed"
        if not self.stages:
            return "not_started"
        name, stage = list(self.stages.items())[-1]
        if stage.started_s is None:
            return f"{name.value}_queued"
        # Between two resources the task is travelling for half an RTT.
        return f"{name.value}_active" if stage.ended_s is None else f"{name.value}_left"
