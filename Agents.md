# AGENTS.md — Satellite Computation Offloading Project

## Project goal

Implement and evaluate the approved 10-ECTS project: **Resource-Aware Deep Reinforcement Learning for Computation Offloading in LEO Satellite Edge Networks**.

The report draft is due Thursday. Prioritize a credible, reproducible end-to-end prototype by Monday, then evaluation, figures, analysis, and report support Tuesday–Thursday.

## Scope and system model

- Simulate a resource-constrained device choosing between local execution and offloading to a remote terrestrial edge server.
- A LEO/Starlink link is the communication path to that server.
- Satellites are not compute hosts in the current scope. Do not silently add onboard satellite computation.
- Binary action: local execution or remote offloading.
- Entire project is software simulation; physical phone, Raspberry Pi, satellite, or datacenter access is unnecessary.
- Keep the system generic (IoT, embedded devices, drones, robotics, connected vehicles, phones—not phones only).
- Security/reliability extensions, if any, must be simulated, labeled, and secondary.

## Research and modeling principles

- Inspect actual data and documentation before assuming column names, units, sampling frequency, timestamp semantics, or measurement meaning.
- Potential files may include `all_metrics.csv`, latency/throughput/jitter CSVs, antenna metrics, and metadata JSON. These are possibilities, not guaranteed schemas.
- Never invent dataset fields or claim a measurement exists before verifying it.
- Keep raw source data unchanged; derived data belongs in `data/processed/`.
- Avoid temporal leakage; use chronological splits when appropriate and document them.
- Distinguish measured network traces from simulated task parameters, CPU capacity, server load, and assumptions.
- Avoid double-counting RTT and one-way/transfer delays. Explicitly document latency conventions.
- Clearly label assumptions, synthetic variables, limitations, and results.

## Proposed implementation

Use Python, Pandas, Gymnasium, and Stable-Baselines3 PPO unless repository/environment constraints justify otherwise.

Minimal pipeline:

- dataset inspection and preprocessing;
- network-trace representation based on measured data;
- configurable task generator (input/output size and compute demand);
- local execution model;
- remote execution model including upload, network, server execution, and return transfer;
- Gymnasium environment with valid observation/action/reward/termination semantics;
- PPO training script;
- evaluation and transparent baseline policies.

Potential state features, subject to inspection and justification:

- measured network latency and throughput;
- task input/output size and CPU-cycle demand;
- local compute capacity/load;
- remote server load;
- deadline/task constraints.
  Do not include every feature automatically; use only justified and correctly modeled values.

## Baselines and evaluation

Compare PPO against honest baselines:

- local-only;
- remote-only;
- latency/cost-aware threshold heuristic;
- optionally an oracle bound, with assumptions clearly stated.

Never weaken baselines to make PPO appear better. In a fully observable deterministic environment, a heuristic may outperform PPO; report honestly.

Candidate metrics:

- mean/distribution of task completion time;
- task success rate;
- deadline-miss rate;
- energy only if a defensible energy model is implemented;
- offloading fraction;
- robustness/generalization on held-out traces;
- multiple random seeds when feasible.

Do not use classification accuracy as the primary PPO metric. Do not claim PPO superiority without evidence.

## Repository conventions

Respect existing repository structure. A possible structure:

```text
data/raw/
data/processed/
notebooks/
src/data/
src/environment/
src/agents/
src/evaluation/
src/utils/
tests/
experiments/
models/
results/figures/
results/tables/
```

- Write readable, modular code; use type hints where useful and docstrings for public/non-obvious functions.
- Centralize configuration where practical.
- Avoid needless abstractions, premature optimization, and dependencies without clear benefit.
- Never commit secrets, credentials, virtual environments, caches, large raw datasets, or checkpoints unless explicitly requested.
- Check `.gitignore` before adding data/results.

## Teach while implementing

The user is learning and wants to understand—not blindly copy—implementation. For each substantial change:

1. State the immediate objective and why it matters.
2. Briefly explain design and assumptions.
3. Make the smallest useful implementation increment.
4. Explain important code and commands in plain language.
5. Give exact commands to run from repository root.
6. Include a verification step and expected type of output, never fabricated output.
7. When interactive progress is appropriate, ask for outputs/errors before advancing.

Do not dump a giant codebase at once. Prefer a working vertical slice, then iterate.

## Deadline priorities

### Prototype by Monday

- Dataset understood and minimally prepared.
- Network trace/simulation runs.
- Local and offload actions execute correctly.
- Gymnasium environment passes basic sanity tests.
- PPO training starts and completes a small run.
- At least one baseline is executable.
- A reproducible evaluation produces initial metrics.

If PPO or dataset suitability is blocked, clearly state the blocker and implement the smallest defensible fallback. Never fabricate training/results.

### Tuesday–Thursday

- Run comparisons and repeated seeds as feasible.
- Produce reproducible plots/tables.
- Analyze results, assumptions, limitations, and generalization.
- Draft report using actual implementation and measured outputs.
- Distinguish preliminary findings from established conclusions.

## Integrity and file safety

- Never fabricate measurements, experiment outputs, citations, or dataset provenance.
- Do not present simulated capability as real-world deployment.
- Do not claim access to files, terminal, or dataset unless actually available.
- Explain destructive changes and ask before proceeding.
- Review existing files before overwriting; prefer small, reviewable diffs.
