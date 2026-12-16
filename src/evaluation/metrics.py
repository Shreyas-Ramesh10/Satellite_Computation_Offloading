"""Metrics calculated from a finished simulation. No reward is defined here.

How unfinished tasks are handled
--------------------------------
Tasks still in the system at the horizon are always counted and never dropped:

* If the deadline has already passed, the task is a definite deadline MISS.
* Otherwise its outcome is UNDECIDED: it might still have finished in time.

Because of the undecided tasks, the deadline success rate is given as a range.
``deadline_success_min`` counts them all as misses and ``deadline_success_max``
counts them all as successes.

Latency and waiting averages can only include COMPLETED tasks. They look too
good when a policy leaves many tasks unfinished, so always report them together
with the number of unfinished tasks.
"""

import pandas as pd

from src.environment.simulator import SimulationResult
from src.environment.task_lifecycle import ResourceName, Route, TaskRecord


def _deadline_met(record: TaskRecord, horizon_s: float) -> bool | None:
    """True, False, or None if the horizon came before the outcome was known."""
    if record.latency_s is not None:
        return record.latency_s <= record.task.deadline_s
    if horizon_s - record.arrival_s >= record.task.deadline_s:
        return False
    return None


def _total(values: list[float | None]) -> float:
    return float(sum(value for value in values if value is not None))


def task_table(result: SimulationResult) -> pd.DataFrame:
    """Return one row per task, including unfinished ones.

    For a completed task: latency = waiting + service + travel. For an unfinished
    task the sums cover finished steps only, and its latency is missing.
    """
    rows = []
    for record in result.records:
        stages = record.stages
        row = {
            "task_id": record.task_id,
            "arrival_s": record.arrival_s,
            "route": None if record.route is None else record.route.name.lower(),
            "status": record.status,
            "completed": record.completed_s is not None,
            "completed_s": record.completed_s,
            "latency_s": record.latency_s,
            "deadline_s": record.task.deadline_s,
            "deadline_met": _deadline_met(record, result.horizon_s),
            "waiting_s": _total([stage.waiting_s for stage in stages.values()]),
            "service_s": _total([stage.service_s for stage in stages.values()]),
            "travel_s": _travel_s(record),
        }
        for name in ResourceName:
            stage = stages.get(name)
            row[f"{name.value}_queued_s"] = stage.queued_s if stage else None
            row[f"{name.value}_started_s"] = stage.started_s if stage else None
            row[f"{name.value}_ended_s"] = stage.ended_s if stage else None
            row[f"{name.value}_waiting_s"] = stage.waiting_s if stage else None
            row[f"{name.value}_service_s"] = stage.service_s if stage else None
        rows.append(row)

    table = pd.DataFrame(rows)
    if not table.empty:
        # Nullable type: True / False / missing (undecided).
        table["deadline_met"] = table["deadline_met"].astype("boolean")
    return table


def _travel_s(record: TaskRecord) -> float:
    """Signal travel time: from leaving one resource to joining the next queue."""
    total = 0.0
    for left, entered in [
        (ResourceName.UPLINK, ResourceName.EDGE_CPU),
        (ResourceName.EDGE_CPU, ResourceName.DOWNLINK),
    ]:
        if entered in record.stages:
            total += record.stages[entered].queued_s - record.stages[left].ended_s
    return total


def _utilization(result: SimulationResult, name: ResourceName) -> float:
    """Share of the episode in which a resource was busy."""
    busy_s = 0.0
    for record in result.records:
        stage = record.stages.get(name)
        if stage is not None and stage.started_s is not None:
            # A service cut off by the horizon was busy until then.
            end_s = result.horizon_s if stage.ended_s is None else stage.ended_s
            busy_s += end_s - stage.started_s
    return busy_s / result.horizon_s


def summarize(result: SimulationResult) -> dict[str, float]:
    """Return totals for one episode. Undefined averages are NaN, never zero."""
    arrived = len(result.records)
    outcomes = [_deadline_met(record, result.horizon_s) for record in result.records]
    latencies = pd.Series([r.latency_s for r in result.records], dtype=float).dropna()
    waits = pd.Series(
        [
            _total([stage.waiting_s for stage in r.stages.values()])
            for r in result.records if r.completed_s is not None
        ],
        dtype=float,
    )
    met, missed, undecided = (outcomes.count(value) for value in (True, False, None))

    def share(count: int) -> float:
        return count / arrived if arrived else float("nan")

    summary = {
        "arrived": arrived,
        "completed": len(latencies),
        "unfinished": arrived - len(latencies),
        "offloaded": sum(r.route is Route.REMOTE for r in result.records),
        "offloaded_fraction": share(sum(r.route is Route.REMOTE for r in result.records)),
        "deadline_met": met,
        "deadline_missed": missed,
        "deadline_undecided": undecided,
        "deadline_success_min": share(met),
        "deadline_success_max": share(met + undecided),
        "completed_mean_latency_s": latencies.mean(),
        "completed_p95_latency_s": latencies.quantile(0.95),
        "completed_mean_waiting_s": waits.mean(),
    }
    for name in ResourceName:
        summary[f"{name.value}_utilization"] = _utilization(result, name)
    return summary
