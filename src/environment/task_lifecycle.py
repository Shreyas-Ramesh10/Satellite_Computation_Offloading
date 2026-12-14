"""Task states, the allowed transitions, and the record kept for each task.

Local:   CREATED -> LOCAL_QUEUED -> LOCAL_EXECUTING -> COMPLETED
Remote:  CREATED -> UPLOAD_QUEUED -> UPLOADING -> EDGE_QUEUED -> EDGE_EXECUTING
                 -> DOWNLOAD_QUEUED -> DOWNLOADING -> COMPLETED

Signal travel time (half an RTT each way) has no state of its own:

* UPLOADING lasts until the data has ARRIVED at the server, which is half an
  RTT after the uplink was released.
* DOWNLOAD_QUEUED begins when the server finishes, so it includes the half RTT
  before the result joins the downlink queue.

``StageTimes`` describes resource use only and excludes travel. For exact
timing, use the stages rather than the states.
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


class TaskState(Enum):
    CREATED = "created"
    LOCAL_QUEUED = "local_queued"
    LOCAL_EXECUTING = "local_executing"
    UPLOAD_QUEUED = "upload_queued"
    UPLOADING = "uploading"
    EDGE_QUEUED = "edge_queued"
    EDGE_EXECUTING = "edge_executing"
    DOWNLOAD_QUEUED = "download_queued"
    DOWNLOADING = "downloading"
    COMPLETED = "completed"


ALLOWED_TRANSITIONS = {
    TaskState.CREATED: {TaskState.LOCAL_QUEUED, TaskState.UPLOAD_QUEUED},
    TaskState.LOCAL_QUEUED: {TaskState.LOCAL_EXECUTING},
    TaskState.LOCAL_EXECUTING: {TaskState.COMPLETED},
    TaskState.UPLOAD_QUEUED: {TaskState.UPLOADING},
    TaskState.UPLOADING: {TaskState.EDGE_QUEUED},
    TaskState.EDGE_QUEUED: {TaskState.EDGE_EXECUTING},
    TaskState.EDGE_EXECUTING: {TaskState.DOWNLOAD_QUEUED},
    TaskState.DOWNLOAD_QUEUED: {TaskState.DOWNLOADING},
    TaskState.DOWNLOADING: {TaskState.COMPLETED},
    TaskState.COMPLETED: set(),
}


@dataclass
class StageTimes:
    """When a task used one resource. None means "has not happened (yet)"."""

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
    state: TaskState = TaskState.CREATED
    stages: dict[ResourceName, StageTimes] = field(default_factory=dict)
    history: list[tuple[float, TaskState]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.history.append((self.arrival_s, self.state))

    def transition(self, new_state: TaskState, time_s: float) -> None:
        """Move to ``new_state``, refusing illegal steps and time travel."""
        if new_state not in ALLOWED_TRANSITIONS[self.state]:
            raise ValueError(
                f"Task {self.task_id}: illegal transition {self.state.name} -> {new_state.name}"
            )
        if time_s < self.history[-1][0]:
            raise ValueError(f"Task {self.task_id}: transition would go back in time")
        self.state = new_state
        self.history.append((time_s, new_state))

    @property
    def completed_s(self) -> float | None:
        return self.history[-1][0] if self.state is TaskState.COMPLETED else None

    @property
    def latency_s(self) -> float | None:
        """End-to-end time from arrival, or None if the task is unfinished."""
        return None if self.completed_s is None else self.completed_s - self.arrival_s
