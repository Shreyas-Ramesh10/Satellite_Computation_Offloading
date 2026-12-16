"""Compare PPO with the baselines on identical held-out episodes.

Run from the repository root:

    python -m src.evaluation.evaluate                      # validation split
    python -m src.evaluation.evaluate --split test         # final results only

Every policy faces the same trace windows and the same tasks, so differences
come from the decisions alone. Use the validation split while developing. The
test split should be looked at once, after all choices have been made.

Results per episode are written to results/tables/.
"""

import argparse
from collections.abc import Callable

import numpy as np
import pandas as pd

from src.agents.baselines import FasterRoutePolicy, local_only, remote_only
from src.agents.train_ppo import MODEL_DIR, TRACE_PATH, PPOPolicy
from src.data.load_dataset import PROJECT_ROOT
from src.environment.compute_model import ComputeConfig
from src.environment.network_model import THROUGHPUT_TOOLS
from src.environment.network_trace import NetworkTrace
from src.environment.offloading_env import HORIZON_S, SPLITS, split_start_times
from src.environment.simulator import Observation, OffloadingSimulator
from src.environment.workload import EXPLORATORY_ARRIVAL_RATES, generate_workload
from src.evaluation.metrics import summarize

TABLE_DIR = PROJECT_ROOT / "results" / "tables"
REFERENCE_POLICY = "queue_aware"

Policy = Callable[[Observation], int]


def baseline_policies(compute: ComputeConfig) -> dict[str, Policy]:
    return {
        "local_only": local_only,
        "remote_only": remote_only,
        "queue_blind": FasterRoutePolicy(compute, queue_aware=False),
        REFERENCE_POLICY: FasterRoutePolicy(compute, queue_aware=True),
    }


def evaluate(
    policies: dict[str, Policy],
    network: NetworkTrace,
    split: str,
    episodes: int,
    compute: ComputeConfig = ComputeConfig(),
) -> pd.DataFrame:
    """Return one row of metrics per policy, load level and episode."""
    starts = split_start_times(network, split)
    if episodes < 1 or len(starts) < episodes:
        raise ValueError(f"'{split}' has {len(starts)} valid starts; cannot use {episodes}")
    # Evenly spread over the split, so all times of day are represented.
    chosen = [starts[int(i)] for i in np.linspace(0, len(starts) - 1, episodes)]

    rows = []
    for load, rate in EXPLORATORY_ARRIVAL_RATES.items():
        for episode, start_s in enumerate(chosen):
            # The split is part of the seed: validation and test tasks differ.
            seed = [list(SPLITS).index(split), episode]
            workload = generate_workload(rate, HORIZON_S, seed)
            simulator = OffloadingSimulator(workload, network, compute, HORIZON_S, start_s)
            for name, policy in policies.items():
                metrics = summarize(simulator.run(policy))
                rows.append({
                    "split": split, "tool": network.tool, "load": load,
                    "episode": episode, "start_s": start_s, "policy": name, **metrics,
                })
    return pd.DataFrame(rows)


def compare(results: pd.DataFrame) -> pd.DataFrame:
    """Average over episodes, with paired differences to the queue-aware rule.

    ``diff`` is the mean difference in deadline success within the same episode,
    with unfinished tasks counted as misses.

    ``diff_ci95`` is the half-width of an APPROXIMATE 95% confidence interval:
    1.96 x the standard error over episodes, a normal approximation. With 20
    episodes a t-interval would use about 2.09, roughly 7% wider. It covers
    variation between episodes only, not between PPO training seeds or other
    datasets. If it is larger than the difference, there is no clear winner.

    The latency columns cover COMPLETED tasks only, and one congested episode can
    dominate their average. Always read them together with ``unfinished``.
    """
    columns = [
        "deadline_success_min", "completed_mean_latency_s", "completed_p95_latency_s",
        "unfinished", "offloaded_fraction", "local_cpu_utilization", "uplink_utilization",
    ]
    groups = ["load", "policy"]
    table = results.groupby(groups, sort=False)[columns].mean()

    wide = results.pivot(
        index=["load", "episode"], columns="policy", values="deadline_success_min"
    )
    difference = wide.sub(wide[REFERENCE_POLICY], axis=0).stack().rename("difference")
    statistics = difference.groupby(groups).agg(["mean", "sem"])
    table["diff"] = statistics["mean"]
    table["diff_ci95"] = 1.96 * statistics["sem"]
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate offloading policies.")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--tool", choices=THROUGHPUT_TOOLS, default="speedtest")
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()

    compute = ComputeConfig()
    network = NetworkTrace.from_csv(TRACE_PATH, tool=args.tool)
    policies = baseline_policies(compute)
    for path in sorted(MODEL_DIR.glob(f"ppo_{args.tool}_seed*.zip")):
        policies[path.stem] = PPOPolicy(path, compute, network.max_age_s)
    if len(policies) == len(baseline_policies(compute)):
        print("No trained PPO model found: evaluating the baselines only.")

    results = evaluate(policies, network, args.split, args.episodes, compute)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    output = TABLE_DIR / f"{args.split}_{args.tool}.csv"
    results.to_csv(output, index=False)
    print(compare(results).round(3).to_string())
    print(f"\nSaved per-episode results: {output}")


if __name__ == "__main__":
    main()
