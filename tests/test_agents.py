"""Tests for baselines, the Gymnasium environment, PPO and evaluation."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import PPO

from src.agents.baselines import FasterRoutePolicy, estimate_routes, local_only, remote_only
from src.agents.train_ppo import PPOPolicy
from src.environment.compute_model import ComputeConfig
from src.environment.network_trace import NetworkTrace
from src.environment.offloading_env import (
    SPLITS,
    OffloadingEnv,
    encode_observation,
    split_start_times,
    task_reward,
)
from src.environment.simulator import OffloadingSimulator
from src.environment.task_generator import Task
from src.environment.workload import Arrival
from src.evaluation.evaluate import baseline_policies, compare, evaluate
from tests.trace_factory import READY_S, make_trace

# Local 4 s. Remote 1.54 s: upload 1.0, edge 0.4, download 0.1, RTT 0.04.
COMPUTE = ComputeConfig(local_cpu_ghz=1, remote_cpu_ghz=10)
TASK = Task(input_mb=5, output_mb=1, cpu_cycles=4e9, deadline_s=2)
LIGHT = Task(input_mb=5, output_mb=1, cpu_cycles=0.5e9, deadline_s=2)  # 0.5 s vs 1.19 s


def start(tasks, start_s=READY_S):
    workload = [Arrival(i, 0.0, task) for i, task in enumerate(tasks)]
    sim = OffloadingSimulator(workload, NetworkTrace(make_trace()), COMPUTE, 100, start_s)
    return sim, sim.reset()


# --- Baselines ------------------------------------------------------------

def test_estimate_equals_the_real_outcome_in_an_empty_system():
    sim, observation = start([TASK])
    estimate = estimate_routes(observation, COMPUTE)
    assert estimate.local_run_s == pytest.approx(4)
    assert estimate.remote_run_s == pytest.approx(1.54)
    assert estimate.local_wait_s == estimate.remote_wait_s == 0
    sim.step(1)
    assert sim.result().records[0].latency_s == pytest.approx(estimate.remote_run_s)


def test_faster_route_is_chosen_in_an_empty_system():
    for queue_aware in (True, False):
        policy = FasterRoutePolicy(COMPUTE, queue_aware)
        assert policy(start([TASK])[1]) == 1
        assert policy(start([LIGHT])[1]) == 0


def test_only_the_queue_aware_rule_reacts_to_waiting_work():
    sim, _ = start([TASK, TASK, TASK, TASK])
    for _ in range(3):
        observation = sim.step(1)
    # Three uploads are ahead: 3 s waiting + 1.54 s is slower than 4 s locally.
    assert estimate_routes(observation, COMPUTE).remote_wait_s == pytest.approx(3)
    assert FasterRoutePolicy(COMPUTE, queue_aware=True)(observation) == 0
    assert FasterRoutePolicy(COMPUTE, queue_aware=False)(observation) == 1


def test_unknown_network_falls_back_to_local():
    # At 40 s the first test is in effect, but the device cannot know it yet.
    _, observation = start([TASK], start_s=40.0)
    assert not observation.network.valid
    assert estimate_routes(observation, COMPUTE) is None
    assert FasterRoutePolicy(COMPUTE)(observation) == 0


# --- Environment ----------------------------------------------------------

def make_env(horizon_s=60.0):
    return OffloadingEnv(
        NetworkTrace(make_trace()), [60.0, 120.0, 600.0], COMPUTE, [0.5, 2.0], horizon_s
    )


def test_environment_follows_the_gymnasium_rules():
    check_env(make_env(), skip_render_check=True)


def test_same_seed_gives_the_same_episode():
    def play(seed):
        env = make_env()
        observation, _ = env.reset(seed=seed)
        history, done = [observation.tolist()], False
        while not done:
            observation, reward, done, truncated, _ = env.step(len(history) % 2)
            assert env.observation_space.contains(observation)
            assert not truncated
            history.append([*observation.tolist(), reward])
        return history
    assert play(1) == play(1)
    assert play(1) != play(2)


def test_observation_vector_holds_the_documented_values():
    sim, _ = start([TASK, LIGHT])
    vector = encode_observation(sim.step(1), COMPUTE, max_age_s=600)
    expected = [0, 1, 0.5, 1.19, 1, 2, 1, 22 / 600, 0, 0]
    assert vector.tolist() == pytest.approx(expected, abs=1e-6)


def test_observation_vector_for_an_unknown_network():
    _, observation = start([TASK], start_s=40.0)
    vector = encode_observation(observation, COMPUTE, max_age_s=600)
    assert vector.tolist() == pytest.approx([0, 0, 4, 0, 0, 2, 0, 0, 0, 0])


def test_reward_for_success_miss_and_unfinished():
    sim, _ = start([TASK])
    sim.step(1)
    assert task_reward(sim.last_placed(), 100) == pytest.approx(1 - 0.154)
    sim, _ = start([TASK])
    sim.step(0)
    assert task_reward(sim.last_placed(), 100) == pytest.approx(-0.4)
    endless = Task(input_mb=5, output_mb=1, cpu_cycles=500e9, deadline_s=2)
    sim, _ = start([endless])
    sim.step(0)
    assert task_reward(sim.last_placed(), 100) == pytest.approx(-1)  # 100 s, limited to 10 s


def test_splits_are_chronological_and_never_share_a_window():
    network = NetworkTrace(make_trace(n_cycles=200))
    horizon_s = 300
    windows = {name: split_start_times(network, name, horizon_s) for name in SPLITS}
    assert all(windows.values())
    assert max(windows["train"]) + horizon_s <= min(windows["validation"])
    assert max(windows["validation"]) + horizon_s <= min(windows["test"])


# --- PPO and evaluation ---------------------------------------------------

def test_ppo_trains_saves_and_acts(tmp_path):
    """Checks the plumbing only. It says nothing about the quality of PPO."""
    model = PPO("MlpPolicy", make_env(), n_steps=64, batch_size=32, seed=0, device="cpu")
    model.learn(128)
    model.save(tmp_path / "model.zip")
    policy = PPOPolicy(tmp_path / "model.zip", COMPUTE, max_age_s=600)
    assert policy(start([TASK])[1]) in (0, 1)


def test_all_policies_face_the_same_tasks():
    network = NetworkTrace(make_trace(n_cycles=200))
    policies = {**baseline_policies(COMPUTE), "copy": FasterRoutePolicy(COMPUTE)}
    results = evaluate(policies, network, "validation", episodes=2, compute=COMPUTE)
    assert len(results) == len(policies) * 3 * 2  # policies x loads x episodes
    assert (results.groupby(["load", "episode"])["arrived"].nunique() == 1).all()

    table = compare(results)
    for load in ["low", "medium", "high"]:
        assert table.loc[(load, "queue_aware"), "diff"] == 0
        assert table.loc[(load, "copy"), "diff"] == 0
        assert table.loc[(load, "local_only"), "offloaded_fraction"] == 0
        assert table.loc[(load, "remote_only"), "offloaded_fraction"] == 1


def test_evaluation_rejects_more_episodes_than_available():
    network = NetworkTrace(make_trace(n_cycles=200))
    with pytest.raises(ValueError, match="valid starts"):
        evaluate({"local": local_only}, network, "test", episodes=10_000)


def test_fixed_policies():
    _, observation = start([TASK])
    assert (local_only(observation), remote_only(observation)) == (0, 1)
    assert np.isscalar(local_only(observation))
