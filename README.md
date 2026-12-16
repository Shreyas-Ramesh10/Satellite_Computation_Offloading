# Satellite_Computation_Offloading
AAU University Project on Resource Aware computation offloading using LEO Satellites.

**Resource-Aware Deep Reinforcement Learning for Computation Offloading in LEO Satellite Edge Networks**

## Purpose and scope

A resource-constrained device (an IoT node, drone, robot, vehicle or phone)
receives computation tasks. For each task it decides to either:

- **run it locally** on its own CPU, or
- **offload it** over a Starlink (LEO satellite) link to a terrestrial edge server.

The satellite only carries data; it never computes. A PPO agent learns this
binary decision and is compared with simple rule-based policies.

Everything is a software simulation. Only the network conditions come from
real measurements. Tasks, arrival rates, CPU speeds and the edge server are
simulated assumptions.

## Repository structure

```text
data/raw/            measured Starlink files (never modified)
data/processed/      starlink_may_2026.csv, built by the preprocessing step
src/data/            loading, validating and preprocessing the raw files
src/environment/     compute, network and task models, trace mapping,
                     workload, queueing simulator, Gymnasium environment
src/agents/          rule-based baselines and PPO training
src/evaluation/      evaluation script and metrics
src/utils/           input validation helpers
tests/               pytest test suite
models/              trained PPO models (ignored by Git, keep a backup)
results/tables/      per-episode evaluation results
```

## Dataset

The raw files in `data/raw/` are Starlink measurements. `metadata.json`
records the following for the primary run:

- project field: "NEXASPHERE", project number 101192912
- 2026-05-11 12:06 UTC to 2026-05-18 12:07 UTC (168 hours)
- one measurement cycle every 60 s; a throughput test every 5th cycle
- ping to 8.8.8.8 and 1.1.1.1, 20 pings per cycle
- throughput with speedtest-cli 2.1.3 and iperf3 3.9 (TCP, 20 s iperf3 tests)
- Ethernet connection to the Starlink dish

The raw files also contain a shorter, separate run (28-29 April 2026). It is
not used in the experiments.

**Preprocessing** (`src/data/preprocess.py`) combines the raw files into one
row per measurement cycle: 8,857 cycles for the May run.

- A missing throughput value stays missing; it is never treated as 0 Mbps.
- Runs are never joined with each other.
- For each cycle, the last throughput result from an EARLIER cycle is stored,
  with its age. This is what a device could know at that moment.

**How the simulator uses the trace** (`src/environment/network_trace.py`):

- Conditions are piecewise constant: each measurement holds until the next
  one, for at most 600 s.
- A throughput result affects the simulated link from its own timestamp, but
  the policy only learns it from the next cycle onwards.
- 10-minute windows without valid measurements throughout are skipped.
- Speedtest throughput is the primary capacity. iperf3 is available for a
  sensitivity check (`--tool iperf3`).
- RTT is the average ping to 8.8.8.8, used as a stand-in for the RTT to the
  edge server. Half of it is added after the upload and half before the download.

## Installation

Developed and tested with Python 3.13 on Windows.

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` pins numpy, pandas, gymnasium, stable-baselines3 and pytest.
PyTorch is installed automatically as a dependency of stable-baselines3 and is
not pinned. Training runs on the CPU.

## How to run

Run every command from the repository root.

**1. Build the processed trace.** This step is optional, because
`data/processed/starlink_may_2026.csv` is already included. It overwrites that
file.

```bash
python -m src.data.preprocess
```

**2. Run the tests.**

```bash
python -m pytest
```

**3. Train PPO.** Saves `models/ppo_<tool>_seed<seed>.zip` and overwrites an
existing model with the same name. The defaults are `--tool speedtest` and
`--timesteps 500000`.

```bash
python -m src.agents.train_ppo --seed 0
python -m src.agents.train_ppo --seed 1
python -m src.agents.train_ppo --seed 2
```

**4. Evaluate.** Compares the four baselines and every
`models/ppo_<tool>_seed*.zip` on identical episodes. It prints a summary and
**overwrites** `results/tables/<split>_<tool>.csv`. The defaults are
`--split validation`, `--tool speedtest` and `--episodes 20`.

```bash
python -m src.evaluation.evaluate
python -m src.evaluation.evaluate --split test   # final results only, run once
```

## Train / validation / test separation

The May trace is split by time: 0-70% train, 70-85% validation and 85-100%
test. Every 10-minute episode lies entirely inside one split, so no time
window is shared between splits.

- PPO trains on the training split only.
- Use the validation split while developing.
- Run the test split once, after all choices are final.

Evaluation uses 20 windows spread evenly over a split. Each window is run at
three synthetic load levels: 0.5, 1.5 and 2.5 tasks/s. All policies face the
same windows and the same tasks.

## Policies, reward and metrics

| Policy | Rule |
|---|---|
| `local_only` / `remote_only` | Always local / always offload |
| `queue_blind` | Faster route, assuming empty queues |
| `queue_aware` | Faster route, including work already queued; the main reference for PPO |
| PPO | Learned from 10 observation features |

All policies receive the same causal observation. PPO also gets the deadline,
measurement age and queue lengths, which the rules do not use. Its time
features are clipped at 10 s. The module docstrings of
`src/agents/baselines.py` and `src/environment/offloading_env.py` describe
exactly what each policy uses.

PPO's reward per task is

    r = (1 if the deadline is met, else 0) - 0.1 * min(latency_s, 10)

Latency beyond 10 s costs nothing extra. Combined with the clipped
observations, this lets a policy abandon a badly congested queue, so always
report unfinished tasks together with deadline success.

Main metrics (`src/evaluation/metrics.py`):

- deadline success, with unfinished tasks counted as misses
- unfinished tasks
- mean and 95th-percentile latency, over **completed tasks only**
- share of tasks offloaded
- resource utilisation

The comparison with `queue_aware` is paired by episode. Its 95% interval is an
approximate normal interval over episodes only, not over training seeds.

## Preliminary validation results

These come from `results/tables/validation_speedtest.csv`: 20 episodes per
load, Speedtest throughput, and three PPO training seeds. They are not final
results.

| Deadline success | Low | Medium | High |
|---|---|---|---|
| local_only | 0.603 | 0.009 | 0.002 |
| remote_only | 0.809 | 0.526 | 0.064 |
| queue_blind | 0.881 | 0.781 | 0.631 |
| queue_aware | 0.891 | 0.833 | 0.713 |
| PPO, 3 seeds | 0.886-0.888 | 0.827-0.829 | 0.729-0.737 |

- At low and medium load, PPO is slightly behind the queue-aware rule.
- At high load, PPO's deadline success is about 2 percentage points higher.
  Part of that difference comes from a single window with very low upload
  throughput, where unfinished tasks and latency differ strongly between PPO
  seeds.
- These results do not show that PPO is generally better than the queue-aware rule.

## Assumptions and limitations

- Tasks, arrival rates, CPU speeds (1.5 GHz local, 12 GHz edge) and deadlines
  are synthetic. The three load levels are exploratory, not measured.
- The device knows each task's CPU cycles and output size in advance, and the
  current state of the edge server.
- The edge server serves only this device. Queues are unlimited and first come,
  first served.
- RTT to a public DNS server stands in for the RTT to the edge server.
- The simulated link is constant between throughput tests, which are about
  345 s apart. The policy therefore often knows the current throughput exactly,
  and fast changes on the satellite link are not represented.
- Small transfers are optimistic: no connection setup and no TCP slow start.
- There is no energy model.
- The data covers one location and one week. Windows with long measurement gaps
  are excluded, so outages are under-represented.
- The results come from three PPO training seeds and approximate confidence
  intervals.
