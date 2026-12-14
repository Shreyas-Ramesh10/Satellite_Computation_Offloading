"""Tests for the simulator, lifecycle, workload and metrics: python -m pytest

Hand-calculated scenarios use round numbers: local CPU 1 GHz, edge CPU 10 GHz,
40 Mbps up, 80 Mbps down, and 40 ms RTT (20 ms each way).
"""

import math
from dataclasses import replace

import pytest

from src.environment.compute_model import (
    ComputeConfig,
    local_execution_time_s,
    remote_execution_time_s,
)
from src.environment.network_model import NetworkConditions, network_time
from src.environment.network_trace import NetworkTrace, TraceCoverageError
from src.environment.simulator import OffloadingSimulator, Resource
from src.environment.task_generator import Task
from src.environment.task_lifecycle import ResourceName, Route, TaskRecord, TaskState
from src.environment.workload import EXPLORATORY_ARRIVAL_RATES, Arrival, generate_workload
from src.evaluation.metrics import summarize, task_table
from tests.trace_factory import READY_S, make_trace

LOCAL_CPU, UPLINK = ResourceName.LOCAL_CPU, ResourceName.UPLINK
EDGE_CPU, DOWNLINK = ResourceName.EDGE_CPU, ResourceName.DOWNLINK
COMPUTE = ComputeConfig(local_cpu_ghz=1, remote_cpu_ghz=10)

# Local 4 s. Remote: upload 1.0, edge 0.4, download 0.1, travel 0.04 = 1.54 s.
TASK = Task(input_mb=5, output_mb=1, cpu_cycles=4e9, deadline_s=2)


def always(action):
    return lambda observation: action


def simulator(arrivals, horizon_s=100.0, trace=None, start_s=READY_S):
    """``arrivals`` is a list of (arrival time, task); ids follow list order."""
    workload = [Arrival(i, time_s, task) for i, (time_s, task) in enumerate(arrivals)]
    network = NetworkTrace(make_trace() if trace is None else trace)
    return OffloadingSimulator(workload, network, COMPUTE, horizon_s, start_s)


def local_task(seconds, deadline_s=100.0):
    return Task(input_mb=5, output_mb=1, cpu_cycles=seconds * 1e9, deadline_s=deadline_s)


def times(record, resource):
    stage = record.stages[resource]
    return pytest.approx((stage.queued_s, stage.started_s, stage.ended_s))


# --- Hand-calculated timing -----------------------------------------------

def test_single_local_task():
    record = simulator([(2.0, TASK)]).run(always(0)).records[0]
    assert times(record, LOCAL_CPU) == (2, 2, 6)
    assert record.latency_s == pytest.approx(4)
    assert list(record.stages) == [LOCAL_CPU]


def test_single_remote_task_stage_by_stage():
    record = simulator([(0.0, TASK)]).run(always(1)).records[0]
    assert times(record, UPLINK) == (0, 0, 1)
    assert times(record, EDGE_CPU) == (1.02, 1.02, 1.42)
    assert times(record, DOWNLINK) == (1.44, 1.44, 1.54)
    assert record.latency_s == pytest.approx(1.54)


def test_uncontended_remote_latency_equals_the_phase_2_formula():
    record = simulator([(0.0, TASK)]).run(always(1)).records[0]
    network = network_time(TASK.input_mb, TASK.output_mb, NetworkConditions(40, 80, 40))
    expected = network.total_s + remote_execution_time_s(TASK.cpu_cycles, COMPUTE)
    assert record.latency_s == pytest.approx(expected)


def test_three_local_tasks_queue_in_arrival_order():
    arrivals = [(0.0, local_task(3)), (1.0, local_task(1)), (2.0, local_task(1))]
    records = simulator(arrivals).run(always(0)).records
    assert [times(r, LOCAL_CPU) for r in records] == [(0, 0, 3), (1, 3, 4), (2, 4, 5)]
    assert [r.latency_s for r in records] == pytest.approx([3, 3, 3])


def test_travel_time_does_not_occupy_the_link():
    records = simulator([(0.0, TASK), (0.5, TASK)]).run(always(1)).records
    # The second upload starts at 1.00, while task 0 is travelling until 1.02.
    assert times(records[1], UPLINK) == (0.5, 1, 2)
    assert records[0].stages[EDGE_CPU].queued_s == pytest.approx(1.02)


def test_edge_contention_delays_the_second_task():
    heavy = replace(TASK, cpu_cycles=20e9)  # 2 s on the edge CPU
    records = simulator([(0.0, heavy), (0.0, heavy)]).run(always(1)).records
    assert times(records[0], EDGE_CPU) == (1.02, 1.02, 3.02)
    assert times(records[1], EDGE_CPU) == (2.02, 3.02, 5.02)
    assert times(records[1], DOWNLINK) == (5.04, 5.04, 5.14)


def test_downlink_contention_delays_the_second_task():
    big_result = Task(input_mb=5, output_mb=20, cpu_cycles=1e9, deadline_s=99)  # 2 s down
    records = simulator([(0.0, big_result), (0.0, big_result)]).run(always(1)).records
    assert times(records[0], DOWNLINK) == (1.14, 1.14, 3.14)
    assert times(records[1], DOWNLINK) == (2.14, 3.14, 5.14)


def test_routes_do_not_block_each_other():
    actions = iter([0, 1])
    records = simulator([(0.0, TASK), (0.0, TASK)]).run(lambda _: next(actions)).records
    assert records[0].latency_s == pytest.approx(4)
    assert records[1].latency_s == pytest.approx(1.54)


def test_transfer_speed_is_fixed_when_the_transfer_starts():
    # Upload halves to 20 Mbps at trace time 338 s. Starting the episode at 300 s
    # places that change at episode time 38 s.
    trace = make_trace(changes={(5, "speedtest_ul_mbps"): 20.0})
    arrivals = [(37.5, TASK), (50.0, TASK)]
    records = simulator(arrivals, trace=trace, start_s=300.0).run(always(1)).records
    assert records[0].stages[UPLINK].service_s == pytest.approx(1)
    assert records[1].stages[UPLINK].service_s == pytest.approx(2)


def test_empty_result_still_passes_through_the_downlink():
    record = simulator([(0.0, replace(TASK, output_mb=0))]).run(always(1)).records[0]
    assert record.stages[DOWNLINK].service_s == 0
    assert record.latency_s == pytest.approx(1.44)


# --- Simultaneous events --------------------------------------------------

def test_resource_is_released_before_an_arrival_at_the_same_time():
    sim = simulator([(0.0, local_task(1)), (1.0, local_task(1))])
    sim.reset()
    second = sim.step(0)
    assert second.time_s == 1
    assert not second.local_cpu.busy
    assert second.local_cpu.backlog == 0


def test_new_arrival_cannot_overtake_a_waiting_task():
    # At 1.0 s task 0 ends, task 1 is waiting and task 2 arrives.
    arrivals = [(0.0, local_task(1)), (0.5, local_task(1)), (1.0, local_task(1))]
    records = simulator(arrivals).run(always(0)).records
    assert [r.stages[LOCAL_CPU].started_s for r in records] == [0, 1, 2]


def test_simultaneous_arrivals_see_each_other_in_id_order():
    task = local_task(1)
    workload = [Arrival(2, 0.0, task), Arrival(0, 0.0, task), Arrival(1, 0.0, task)]
    sim = OffloadingSimulator(workload, NetworkTrace(make_trace()), COMPUTE, 100, READY_S)
    seen, observation = [], sim.reset()
    while observation is not None:
        seen.append((observation.task_id, observation.local_cpu.queue_length,
                     observation.local_cpu.backlog))
        observation = sim.step(0)
    assert seen == [(0, 0, 0), (1, 0, 1), (2, 1, 2)]


def test_resource_refuses_overlapping_service():
    resource = Resource(LOCAL_CPU)
    for task_id in (0, 1):
        resource.enqueue(TaskRecord(task_id, 0.0, TASK), 0.0)
    assert not resource.is_busy
    resource.start_next(0.0, 1.0)
    assert resource.is_busy
    with pytest.raises(RuntimeError, match="two tasks"):
        resource.start_next(0.5, 1.0)
    resource.finish(1.0)
    assert not resource.is_busy


# --- Lifecycle ------------------------------------------------------------

def test_both_routes_visit_exactly_the_documented_states():
    s = TaskState
    local = simulator([(0.0, TASK)]).run(always(0)).records[0]
    assert [state for _, state in local.history] == [
        s.CREATED, s.LOCAL_QUEUED, s.LOCAL_EXECUTING, s.COMPLETED,
    ]
    remote = simulator([(0.0, TASK)]).run(always(1)).records[0]
    assert [state for _, state in remote.history] == [
        s.CREATED, s.UPLOAD_QUEUED, s.UPLOADING, s.EDGE_QUEUED, s.EDGE_EXECUTING,
        s.DOWNLOAD_QUEUED, s.DOWNLOADING, s.COMPLETED,
    ]


def test_illegal_transitions_are_rejected():
    record = TaskRecord(0, 5.0, TASK)
    with pytest.raises(ValueError, match="illegal"):
        record.transition(TaskState.EDGE_EXECUTING, 6.0)
    with pytest.raises(ValueError, match="back in time"):
        record.transition(TaskState.LOCAL_QUEUED, 4.0)
    record.transition(TaskState.LOCAL_QUEUED, 5.0)
    with pytest.raises(ValueError, match="illegal"):
        record.transition(TaskState.UPLOADING, 6.0)


# --- Observation ----------------------------------------------------------

def test_observed_backlog_of_a_busy_system():
    actions = iter([0, 0, 1, 1])
    arrivals = [(0.0, TASK), (0.0, TASK), (0.0, TASK), (0.0, TASK), (0.5, TASK)]
    sim = simulator(arrivals)
    observation = sim.reset()
    for action in actions:
        observation = sim.step(action)
    assert observation.time_s == 0.5
    # Local: 3.5 s left plus 4 s waiting. Uplink: 2.5 MB left plus 5 MB waiting.
    assert observation.local_cpu.busy and observation.local_cpu.queue_length == 1
    assert observation.local_cpu.backlog == pytest.approx(7.5)
    assert observation.uplink.busy and observation.uplink.queue_length == 1
    assert observation.uplink.backlog == pytest.approx(7.5)
    assert not observation.edge_cpu.busy and observation.edge_cpu.backlog == 0


def test_travelling_tasks_are_visible():
    sim = simulator([(0.0, TASK), (1.01, TASK), (1.43, TASK)])
    sim.reset()
    second = sim.step(1)
    assert (second.tasks_travelling_to_edge, second.tasks_travelling_to_device) == (1, 0)
    assert not second.uplink.busy
    third = sim.step(0)
    assert (third.tasks_travelling_to_edge, third.tasks_travelling_to_device) == (0, 1)


def test_observations_do_not_depend_on_the_future():
    """Change all later arrivals and measurements: the past must look identical."""
    def observations(trace, late_task):
        arrivals = [(t / 2, TASK) for t in range(100)] + [(70.0, late_task)]
        sim = simulator(arrivals, trace=trace, start_s=300.0)
        seen, observation = [], sim.reset()
        while observation is not None and observation.time_s < 50:
            seen.append(observation)
            observation = sim.step(len(seen) % 2)
        return seen

    # The episode covers 300-400 s of the trace. Measurements after 350 s change.
    changes = {(c, "rtt_ms"): 500.0 for c in range(6, 40)}
    changes |= {(c, "speedtest_ul_mbps"): 1.0 for c in range(10, 40, 5)}
    original = observations(make_trace(), TASK)
    assert len(original) == 100
    assert original == observations(make_trace(changes=changes), local_task(50))


def test_observation_shows_known_not_realized_conditions():
    trace = make_trace(changes={(5, "speedtest_ul_mbps"): 20.0})
    sim = simulator([(45.0, TASK)], trace=trace, start_s=300.0)  # trace time 345 s
    observation = sim.reset()
    assert observation.network.upload_mbps == 40  # the new test is not known yet
    sim.step(1)
    assert sim.result().records[0].stages[UPLINK].service_s == pytest.approx(2)


# --- Horizon and metrics --------------------------------------------------

def test_unfinished_tasks_are_kept_and_classified():
    arrivals = [
        (0.0, local_task(4, deadline_s=5)),    # finishes exactly at 4 s, the horizon
        (1.0, local_task(4, deadline_s=2)),    # waiting; deadline passed at 3 s
        (3.0, local_task(4, deadline_s=50)),   # waiting; undecided
    ]
    result = simulator(arrivals, horizon_s=4.0).run(always(0))
    assert [r.state for r in result.records] == [
        TaskState.COMPLETED, TaskState.LOCAL_QUEUED, TaskState.LOCAL_QUEUED,
    ]
    summary = summarize(result)
    assert (summary["arrived"], summary["completed"], summary["unfinished"]) == (3, 1, 2)
    assert summary["deadline_met"] == 1
    assert summary["deadline_missed"] == 1
    assert summary["deadline_undecided"] == 1
    assert summary["deadline_success_min"] == pytest.approx(1 / 3)
    assert summary["deadline_success_max"] == pytest.approx(2 / 3)
    assert summary["local_cpu_utilization"] == pytest.approx(1)


def test_service_cut_off_by_the_horizon_counts_as_busy_time():
    result = simulator([(0.0, TASK)], horizon_s=10.0).run(always(0))
    assert summarize(result)["local_cpu_utilization"] == pytest.approx(0.4)
    result = simulator([(0.0, local_task(50))], horizon_s=10.0).run(always(0))
    assert result.service_log[LOCAL_CPU] == ((0, 0.0, 10.0, False),)
    assert summarize(result)["local_cpu_utilization"] == pytest.approx(1)


def test_deadline_success_and_failure():
    # TASK has a 2 s deadline: remote takes 1.54 s and local takes 4 s.
    assert summarize(simulator([(0.0, TASK)]).run(always(1)))["deadline_met"] == 1
    assert summarize(simulator([(0.0, TASK)]).run(always(0)))["deadline_missed"] == 1


def test_finishing_exactly_on_the_deadline_is_a_success():
    result = simulator([(0.0, local_task(4, deadline_s=4))]).run(always(0))
    assert summarize(result)["deadline_met"] == 1


def test_metrics_without_completed_tasks_are_missing_not_zero():
    summary = summarize(simulator([(0.0, local_task(50))], horizon_s=10.0).run(always(0)))
    assert math.isnan(summary["completed_mean_latency_s"])
    empty = summarize(simulator([]).run(always(0)))
    assert empty["arrived"] == 0
    assert math.isnan(empty["deadline_success_min"])
    assert task_table(simulator([]).run(always(0))).empty


# --- Workload -------------------------------------------------------------

def test_workload_is_reproducible_and_rate_only_changes_timing():
    slow = generate_workload(0.5, 200, seed=3)
    assert slow == generate_workload(0.5, 200, seed=3)
    assert slow != generate_workload(0.5, 200, seed=4)
    fast = generate_workload(2.5, 200, seed=3)
    assert len(fast) > len(slow)
    assert [a.task for a in slow] == [a.task for a in fast[: len(slow)]]


@pytest.mark.parametrize("rate", EXPLORATORY_ARRIVAL_RATES.values())
def test_workload_matches_the_requested_rate(rate):
    horizon_s = 20_000
    workload = generate_workload(rate, horizon_s, seed=0)
    arrival_times = [a.arrival_s for a in workload]
    assert arrival_times == sorted(arrival_times)
    assert 0 <= arrival_times[0] and arrival_times[-1] < horizon_s
    expected = rate * horizon_s
    assert abs(len(workload) - expected) < 4 * math.sqrt(expected)  # 4 standard deviations


# --- Whole-system checks --------------------------------------------------

def recompute_completion(result):
    """Recalculate every completion time without using the event engine.

    For a FCFS server, each task starts when it has joined the queue AND the
    previous task is done. The trace is constant, so durations are known too.
    """
    expected, free = {}, dict.fromkeys(ResourceName, 0.0)

    def serve(name, queued_s, duration_s):
        free[name] = max(queued_s, free[name]) + duration_s
        return free[name]

    for r in sorted(result.records, key=lambda r: (r.arrival_s, r.task_id)):
        if r.route is Route.LOCAL:
            duration = local_execution_time_s(r.task.cpu_cycles, COMPUTE)
            expected[r.task_id] = serve(LOCAL_CPU, r.arrival_s, duration)
        else:
            # With a constant RTT, tasks keep their order through all stages.
            sent = serve(UPLINK, r.arrival_s, r.task.input_mb * 8 / 40)
            done = serve(EDGE_CPU, sent + 0.02, r.task.cpu_cycles / 10e9)
            expected[r.task_id] = serve(DOWNLINK, done + 0.02, r.task.output_mb * 8 / 80)
    return expected


@pytest.mark.parametrize("rate", EXPLORATORY_ARRIVAL_RATES.values())
def test_random_episode_is_consistent(rate):
    horizon_s = 300.0
    workload = generate_workload(rate, horizon_s, seed=11)
    sim = OffloadingSimulator(workload, NetworkTrace(make_trace()), COMPUTE, horizon_s, READY_S)
    policy = lambda observation: observation.task_id % 2
    result = sim.run(policy)

    # No task disappears, and the engine agrees with the independent calculation.
    assert [r.task_id for r in result.records] == [a.task_id for a in workload]
    for task_id, completion_s in recompute_completion(result).items():
        record = result.records[task_id]
        if completion_s <= horizon_s:
            assert record.completed_s == pytest.approx(completion_s)
        else:
            assert record.completed_s is None

    for name, log in result.service_log.items():
        # One service at a time, in the order in which tasks joined the queue.
        assert all(a.end_s <= b.start_s for a, b in zip(log, log[1:]))
        queued = [result.records[i.task_id].stages[name].queued_s for i in log]
        assert queued == sorted(queued)

    # Nothing happens before arrival, and stages follow each other in time.
    for record in result.records:
        previous_end_s = record.arrival_s
        for stage in record.stages.values():
            assert stage.queued_s >= previous_end_s
            assert stage.started_s is None or stage.started_s >= stage.queued_s
            previous_end_s = stage.ended_s

    table = task_table(result)
    done = table[table["completed"]]
    parts = done["waiting_s"] + done["service_s"] + done["travel_s"]
    assert parts.tolist() == pytest.approx(done["latency_s"].tolist())

    # Running the same simulator again must give exactly the same episode.
    assert sim.run(policy) == result


def test_queues_grow_when_load_increases():
    waits, unfinished = [], []
    for rate in EXPLORATORY_ARRIVAL_RATES.values():
        workload = generate_workload(rate, 300.0, seed=5)
        sim = OffloadingSimulator(workload, NetworkTrace(make_trace()), COMPUTE, 300.0, READY_S)
        summary = summarize(sim.run(always(0)))
        waits.append(summary["completed_mean_waiting_s"])
        unfinished.append(summary["unfinished"])
    assert waits == sorted(waits) and waits[-1] > 2 * waits[0]
    assert unfinished == sorted(unfinished) and unfinished[-1] > unfinished[0]


# --- Invalid input --------------------------------------------------------

@pytest.mark.parametrize("action", [2, -1, 0.0, True, None, "1"])
def test_invalid_actions_are_rejected_and_can_be_corrected(action):
    sim = simulator([(0.0, TASK)])
    sim.reset()
    with pytest.raises(ValueError, match="action"):
        sim.step(action)
    assert sim.step(1) is None  # the task was still waiting for a valid decision
    assert sim.result().records[0].completed_s is not None


def test_calls_in_the_wrong_order_are_rejected():
    sim = simulator([(0.0, TASK)])
    with pytest.raises(RuntimeError, match="reset"):
        sim.step(0)
    sim.reset()
    with pytest.raises(RuntimeError, match="not finished"):
        sim.result()
    sim.step(0)
    with pytest.raises(RuntimeError, match="over"):
        sim.step(0)


def test_invalid_workloads_are_rejected():
    network = NetworkTrace(make_trace())
    duplicate = [Arrival(0, 0.0, TASK), Arrival(0, 1.0, TASK)]
    with pytest.raises(ValueError, match="unique"):
        OffloadingSimulator(duplicate, network, COMPUTE, 100, READY_S)
    with pytest.raises(ValueError, match="before the horizon"):
        OffloadingSimulator([Arrival(0, 100.0, TASK)], network, COMPUTE, 100, READY_S)
    with pytest.raises(ValueError, match="arrival_s"):
        Arrival(0, -1.0, TASK)
    for rate, horizon_s, seed in [(0, 10, 1), (-1, 10, 1), (1, 0, 1), (1, 10, None)]:
        with pytest.raises(ValueError):
            generate_workload(rate, horizon_s, seed)


def test_episode_without_trace_coverage_is_rejected():
    with pytest.raises(TraceCoverageError):
        simulator([(0.0, TASK)], start_s=0.0)  # before the first measurement
    with pytest.raises(TraceCoverageError):
        simulator([(0.0, TASK)], horizon_s=1e6)  # beyond the end of the run
