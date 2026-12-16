"""Train PPO on the training part of the May trace.

Run from the repository root:

    python -m src.agents.train_ppo --seed 0

The model is saved to models/ppo_<tool>_seed<seed>.zip. PPO uses the default
Stable-Baselines3 hyperparameters, apart from the settings passed below.
"""

import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from src.data.load_dataset import PROJECT_ROOT
from src.environment.compute_model import ComputeConfig
from src.environment.network_model import THROUGHPUT_TOOLS
from src.environment.network_trace import NetworkTrace
from src.environment.offloading_env import OffloadingEnv, encode_observation, split_start_times
from src.environment.simulator import Observation

TRACE_PATH = PROJECT_ROOT / "data" / "processed" / "starlink_may_2026.csv"
MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_TIMESTEPS = 500_000


def model_path(tool: str, seed: int) -> Path:
    return MODEL_DIR / f"ppo_{tool}_seed{seed}.zip"


class PPOPolicy:
    """Lets a trained model be used like any baseline: observation -> action."""

    def __init__(self, path: Path, compute: ComputeConfig, max_age_s: float) -> None:
        self._model = PPO.load(path, device="cpu")
        self._compute = compute
        self._max_age_s = max_age_s

    def __call__(self, observation: Observation) -> int:
        vector = encode_observation(observation, self._compute, self._max_age_s)
        action, _ = self._model.predict(vector, deterministic=True)
        return int(np.asarray(action).item())


def train(tool: str, seed: int, timesteps: int, output: Path, verbose: int = 1) -> None:
    network = NetworkTrace.from_csv(TRACE_PATH, tool=tool)
    starts = split_start_times(network, "train")
    environments = make_vec_env(lambda: OffloadingEnv(network, starts), n_envs=8, seed=seed)
    model = PPO(
        "MlpPolicy",
        environments,
        n_steps=512,      # 8 environments x 512 = 4,096 decisions per update
        batch_size=256,
        seed=seed,
        device="cpu",     # the network is small; a GPU is not needed
        verbose=verbose,
    )
    model.learn(total_timesteps=timesteps)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO for computation offloading.")
    parser.add_argument("--tool", choices=THROUGHPUT_TOOLS, default="speedtest")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=DEFAULT_TIMESTEPS)
    args = parser.parse_args()

    output = model_path(args.tool, args.seed)
    train(args.tool, args.seed, args.timesteps, output)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
