"""Gymnasium wrapper around the simulator, used to train PPO.

One step is one arriving task, and one episode is one 10-minute window of the
Starlink trace. Each reset draws a random window, arrival rate and workload.

Observation (10 numbers)
------------------------
Calculated from the same causal ``Observation`` that the rule-based policies
receive. Times are in seconds, and every entry is clipped to the range 0-10:

    0 local waiting time        5 task deadline
    1 remote waiting time       6 network state known (1) or not (0)
    2 local execution time      7 age of the upload measurement / maximum age
    3 total remote time without waiting
    4 of which: upload          8, 9 tasks waiting for local CPU / uplink, / 10

If the network state is unknown, entries 1, 3, 4 and 7 are 0 and entry 6 is 0.

PPO compared with the rules:

* Entries 0-3 are exactly what the queue-aware rule compares: it adds 0 + 2
  (local) and 1 + 3 (remote). The queue-blind rule uses only 2 and 3. Entry 6
  matches the rules' fallback to local execution when the network is unknown.
* Entries 4, 5, 7, 8 and 9 (upload share, deadline, measurement age and queue
  lengths) are extra information that no rule uses.
* Neither PPO nor the rules see the downlink backlog.
* Because of the clipping, PPO cannot tell a 10 s wait from a 100 s wait. The
  rules use the unclipped values.

Reward
------
    r = (1 if the task meets its deadline, else 0) - 0.1 * min(latency_s, 10)

Meeting deadlines matters most: one met deadline is worth 10 s of latency, so
this is not pure latency minimisation. The latency part tells a near miss from
a very late task. The weight 0.1 and the 10 s cap are design choices. The
reward is given right after the decision, because the simulator already knows
the task's finish time. This speeds up learning but reveals nothing to the
policy, whose observation stays causal. Tasks unfinished at the horizon earn no
deadline reward, and their latency is counted up to the horizon.

Implication of the 10 s cap: every task later than 10 s gets the same reward,
however late it is. Once a queue is badly congested, sending more tasks there
costs nothing extra, and the clipped observation hides how congested it is. A
policy can therefore learn to abandon one queue to protect the other. That
raises deadline success, but latency and unfinished tasks in the abandoned
queue grow without limit. This occurred in one low-throughput validation
window, so always report unfinished tasks next to deadline success.
"""

from collections.abc import Sequence

import gymnasium as gym
import numpy as np

from src.agents.baselines import estimate_routes
from src.environment.compute_model import ComputeConfig
from src.environment.network_trace import NetworkTrace
from src.environment.simulator import Observation, OffloadingSimulator
from src.environment.task_lifecycle import TaskRecord
from src.environment.workload import EXPLORATORY_ARRIVAL_RATES, generate_workload

HORIZON_S = 600.0
TIME_LIMIT_S = 10.0
LATENCY_WEIGHT = 0.1
OBSERVATION_SIZE = 10

# Chronological split, as fractions of the run. Later data is never used to train.
SPLITS = {"train": (0.0, 0.70), "validation": (0.70, 0.85), "test": (0.85, 1.0)}


def split_start_times(
    network: NetworkTrace, split: str, horizon_s: float = HORIZON_S
) -> list[float]:
    """Return valid episode starts whose WHOLE window lies inside one split."""
    low, high = (fraction * network.duration_s for fraction in SPLITS[split])
    return [s for s in network.valid_start_times(horizon_s) if low <= s and s + horizon_s <= high]


def encode_observation(
    observation: Observation, compute: ComputeConfig, max_age_s: float
) -> np.ndarray:
    """Turn a simulator observation into the vector described above."""
    estimate = estimate_routes(observation, compute)
    vector = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
    vector[0] = observation.local_cpu.backlog
    vector[2] = observation.task.cpu_cycles / (compute.local_cpu_ghz * 1e9)
    vector[5] = observation.task.deadline_s
    if estimate is not None:
        vector[1] = estimate.remote_wait_s
        vector[3] = estimate.remote_run_s
        vector[4] = observation.task.input_mb * 8 / observation.network.upload_mbps
        vector[6] = 1.0
        vector[7] = observation.network.upload_age_s / max_age_s
    vector[8] = observation.local_cpu.queue_length / 10
    vector[9] = observation.uplink.queue_length / 10
    return np.clip(vector, 0.0, TIME_LIMIT_S)


def task_reward(record: TaskRecord, horizon_s: float) -> float:
    """Return the reward for one placed task."""
    if record.latency_s is None:
        met, latency_s = False, horizon_s - record.arrival_s
    else:
        met, latency_s = record.latency_s <= record.task.deadline_s, record.latency_s
    return float(met) - LATENCY_WEIGHT * min(latency_s, TIME_LIMIT_S)


class OffloadingEnv(gym.Env):
    """Binary offloading decisions: 0 = local, 1 = offload."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        network: NetworkTrace,
        start_times_s: Sequence[float],
        compute: ComputeConfig = ComputeConfig(),
        arrival_rates: Sequence[float] = tuple(EXPLORATORY_ARRIVAL_RATES.values()),
        horizon_s: float = HORIZON_S,
    ) -> None:
        if not start_times_s:
            raise ValueError("At least one episode start time is required")
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(0.0, TIME_LIMIT_S, (OBSERVATION_SIZE,), np.float32)
        self._network = network
        self._start_times_s = list(start_times_s)
        self._compute = compute
        self._arrival_rates = list(arrival_rates)
        self._horizon_s = horizon_s

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        observation = None
        while observation is None:  # draw again in the rare case of no tasks at all
            start_s = self._start_times_s[self.np_random.integers(len(self._start_times_s))]
            rate = self._arrival_rates[self.np_random.integers(len(self._arrival_rates))]
            workload = generate_workload(
                rate, self._horizon_s, seed=int(self.np_random.integers(2**31))
            )
            self._simulator = OffloadingSimulator(
                workload, self._network, self._compute, self._horizon_s, start_s
            )
            observation = self._simulator.reset()
        return self._encode(observation), {}

    def step(self, action):
        observation = self._simulator.step(int(action))
        reward = task_reward(self._simulator.last_placed(), self._horizon_s)
        # There is no next decision after the last task, so nothing to bootstrap
        # from: the episode is "terminated" rather than "truncated".
        terminated = observation is None
        vector = (
            np.zeros(OBSERVATION_SIZE, dtype=np.float32) if terminated
            else self._encode(observation)
        )
        return vector, reward, terminated, False, {}

    def _encode(self, observation: Observation) -> np.ndarray:
        return encode_observation(observation, self._compute, self._network.max_age_s)
