"""Plot figures from an existing evaluation CSV. Nothing is simulated or trained.

Run from the repository root:

    python -m src.evaluation.plot_results --split validation --tool speedtest
    python -m src.evaluation.plot_results --split test --tool speedtest

Reads results/tables/<split>_<tool>.csv, as written by src.evaluation.evaluate,
and saves PNG files (300 dpi) to results/figures/<split>_<tool>/. Each split and
tool gets its own folder, so test figures never overwrite validation figures.

How the numbers are calculated
------------------------------
Each CSV row is one episode of one policy at one load. Every value plotted is a
mean over episodes, and error bars are approximate 95% confidence intervals over
episodes (1.96 x standard error), the same normal approximation evaluate.py uses.
They do not cover variation between PPO training seeds.

* Deadline success is ``deadline_success_min``: unfinished tasks count as misses.
* Mean latency is ``completed_mean_latency_s`` and covers COMPLETED tasks only.
  An episode without completed tasks has no value; it is left out of the mean,
  never counted as zero, and the number left out is printed.
* Unfinished tasks are counted per episode, so nothing is dropped.

This script deliberately imports nothing from the project, only pandas, numpy
and matplotlib.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; no window is opened

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"

LOADS = ["low", "medium", "high"]
LOAD_LABELS = {"low": "Low\n(0.5 tasks/s)", "medium": "Medium\n(1.5 tasks/s)",
               "high": "High\n(2.5 tasks/s)"}
BASELINES = ["local_only", "remote_only", "queue_blind", "queue_aware"]
REFERENCE = "queue_aware"
PPO_PREFIX = "ppo_"

# Colours were checked for colour-blind separation in this order. All PPO seeds
# share one colour and are told apart by marker and hatch, because they are
# runs of the same method.
COLOURS = {
    "local_only": "#f2a600",
    "remote_only": "#00b894",
    "queue_blind": "#f47230",
    "queue_aware": "#257de0",
    "ppo": "#008a17",
}
BASELINE_MARKERS = {"local_only": "D", "remote_only": "v", "queue_blind": "P", "queue_aware": "X"}
SEED_MARKERS = ["o", "s", "^", "<", ">"]
SEED_HATCHES = ["", "///", "...", "xxx", "\\\\\\"]
LABELS = {"local_only": "Local only", "remote_only": "Remote only",
          "queue_blind": "Queue-blind rule", "queue_aware": "Queue-aware rule"}
CI_NOTE = "Error bars: approx. 95% CI over {n} episodes (normal approximation)."


def set_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#666666",
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e5e5e5",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "lines.linewidth": 2,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


# --- Reading and summarising the CSV ---------------------------------------

def load_results(split: str, tool: str) -> pd.DataFrame:
    path = TABLE_DIR / f"{split}_{tool}.csv"
    if not path.exists():
        raise SystemExit(
            f"{path} does not exist. Create it first with:\n"
            f"  python -m src.evaluation.evaluate --split {split} --tool {tool}"
        )
    results = pd.read_csv(path)
    missing = {"load", "episode", "policy"} - set(results.columns)
    if missing:
        raise SystemExit(f"{path.name} lacks the columns {sorted(missing)}")
    print(f"Read {path} ({len(results)} rows)")
    return results


def policy_order(results: pd.DataFrame) -> list[str]:
    """Baselines in a fixed order, then PPO seeds, then anything else found."""
    present = list(results["policy"].unique())
    ppo = sorted(p for p in present if p.startswith(PPO_PREFIX))
    others = sorted(p for p in present if p not in BASELINES and p not in ppo)
    return [p for p in BASELINES if p in present] + ppo + others


def style_of(policy: str, ppo_policies: list[str]) -> dict:
    """Colour, marker, hatch and legend label of one policy."""
    if policy in ppo_policies:
        index = ppo_policies.index(policy)
        seed = policy.rsplit("seed", 1)[-1]
        return {"color": COLOURS["ppo"], "marker": SEED_MARKERS[index % len(SEED_MARKERS)],
                "hatch": SEED_HATCHES[index % len(SEED_HATCHES)], "label": f"PPO seed {seed}"}
    return {"color": COLOURS.get(policy, "#666666"), "marker": BASELINE_MARKERS.get(policy, "o"),
            "hatch": "", "label": LABELS.get(policy, policy)}


def summarise(results: pd.DataFrame, column: str) -> pd.DataFrame:
    """Mean, approximate 95% CI half-width and episode count per load and policy.

    Missing values are excluded from that group's mean, and reported.
    """
    missing = results[column].isna()
    if missing.any():
        counts = results[missing].groupby(["load", "policy"]).size()
        print(f"  Note: '{column}' is missing in {missing.sum()} episode(s), excluded "
              f"from those means:\n" + counts.to_string())
    grouped = results.groupby(["load", "policy"])[column]
    table = pd.DataFrame({"mean": grouped.mean(), "n": grouped.count()})
    table["ci95"] = 1.96 * grouped.sem()
    return table


def paired_difference(results: pd.DataFrame, column: str, policies: list[str]) -> pd.DataFrame:
    """Per-episode difference (policy minus queue-aware), averaged per load."""
    wide = results.pivot(index=["load", "episode"], columns="policy", values=column)
    difference = wide[policies].sub(wide[REFERENCE], axis=0)
    long = difference.stack().rename("difference").reset_index()
    grouped = long.groupby(["load", "policy"])["difference"]
    table = pd.DataFrame({"mean": grouped.mean(), "n": grouped.count()})
    table["ci95"] = 1.96 * grouped.sem()
    return table


# --- Plot helpers ----------------------------------------------------------

def grouped_bars(ax, table, policies, ppo_policies, scale: float = 1.0) -> None:
    """One group of bars per load, one bar per policy, with CI error bars."""
    width = 0.8 / len(policies)
    x = np.arange(len(LOADS))
    for i, policy in enumerate(policies):
        style = style_of(policy, ppo_policies)
        rows = [table.loc[(load, policy)] if (load, policy) in table.index else None
                for load in LOADS]
        means = [np.nan if r is None else r["mean"] * scale for r in rows]
        errors = [np.nan if r is None else r["ci95"] * scale for r in rows]
        ax.bar(x - 0.4 + width * (i + 0.5), means, width, yerr=errors,
               color=style["color"], hatch=style["hatch"], edgecolor="white",
               linewidth=1, label=style["label"],
               error_kw={"ecolor": "#333333", "elinewidth": 1, "capsize": 2})
    ax.set_xticks(x, [LOAD_LABELS[load] for load in LOADS])
    ax.set_xlabel("Workload")


def dots(ax, table, policies, ppo_policies, spread: float = 0.6, errors: bool = True) -> None:
    """Means as markers, offset side by side within each load, optionally with CIs.

    Symmetric intervals cannot be drawn on a logarithmic axis (their lower end
    can be below zero), so those plots pass ``errors=False``.
    """
    x = np.arange(len(LOADS))
    offsets = np.linspace(-spread / 2, spread / 2, len(policies)) if len(policies) > 1 else [0]
    for offset, policy in zip(offsets, policies):
        style = style_of(policy, ppo_policies)
        rows = [table.loc[(load, policy)] if (load, policy) in table.index else None
                for load in LOADS]
        means = [np.nan if r is None else r["mean"] for r in rows]
        half_widths = [np.nan if r is None else r["ci95"] for r in rows]
        ax.errorbar(x + offset, means, yerr=half_widths if errors else None,
                    fmt=style["marker"], color=style["color"], markersize=8,
                    markeredgecolor="white", markeredgewidth=1, ecolor=style["color"],
                    elinewidth=1.2, capsize=3, label=style["label"])
    ax.set_xticks(x, [LOAD_LABELS[load] for load in LOADS])
    ax.set_xlabel("Workload")
    ax.set_xlim(-0.6, len(LOADS) - 0.4)


def episode_count(table: pd.DataFrame) -> str:
    """Episodes per mean, e.g. "20", or "18-20" if some values were missing."""
    counts = sorted(table["n"].unique())
    return str(counts[0]) if len(counts) == 1 else f"{counts[0]}-{counts[-1]}"


def episodes_note(table: pd.DataFrame) -> str:
    return CI_NOTE.format(n=episode_count(table))


def finish(fig, path: Path, note: str, rect=(0, 0, 1, 1)) -> None:
    """Lay out, add the footnote below the figure and save."""
    fig.tight_layout(rect=rect)
    fig.text(0.01, -0.02, note, fontsize=8, color="#666666", ha="left", va="top")
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path.relative_to(PROJECT_ROOT)}")


def subtitle(split: str, tool: str) -> str:
    return f"{split.capitalize()} split, {tool} throughput"


# --- The five figures ------------------------------------------------------

def plot_deadline_success(results, policies, ppo, out, caption):
    table = summarise(results, "deadline_success_min")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    grouped_bars(ax, table, policies, ppo, scale=100)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Deadline success (%)")
    ax.set_title(f"Deadline success by workload\n{caption}")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    finish(fig, out / "deadline_success.png",
           "Unfinished tasks count as missed deadlines. " + episodes_note(table))


def plot_mean_latency(results, policies, ppo, out, caption):
    table = summarise(results, "completed_mean_latency_s")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4),
                                      gridspec_kw={"width_ratios": [1.3, 1]})
    dots(left, table, policies, ppo, errors=False)
    left.set_yscale("log")
    left.set_ylabel("Mean latency of completed tasks (s, log scale)")
    left.set_title("(a) All policies")

    close = [p for p in policies if p == REFERENCE or p in ppo]
    dots(right, table, close, ppo, spread=0.4)
    right.set_ylim(bottom=0)
    right.set_ylabel("Mean latency of completed tasks (s)")
    right.set_title("(b) PPO seeds and queue-aware rule, linear scale")

    fig.suptitle(f"Mean latency of completed tasks\n{caption}", fontsize=11)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(labels), loc="lower center",
               bbox_to_anchor=(0.5, 0.0), frameon=False)
    finish(fig, out / "mean_latency.png",
           "Completed tasks only: read together with the unfinished-task figure. Panel (a) "
           "shows means only; in (b) intervals reaching below 0 are cut at the axis.\n"
           + episodes_note(table), rect=(0, 0.09, 1, 1))


def plot_unfinished(results, policies, ppo, out, caption):
    table = summarise(results, "unfinished")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    dots(ax, table, policies, ppo, errors=False)
    # Values range from below 1 to several hundred and can be 0, which a log
    # scale cannot show: symlog is linear below 1 and logarithmic above it.
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(0, max(1.0, table["mean"].max()) * 2)
    ax.set_ylabel("Unfinished tasks per episode\n(linear below 1, log above)")
    ax.set_title(f"Tasks unfinished at the end of the 600 s episode\n{caption}")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    finish(fig, out / "unfinished_tasks.png",
           f"Mean over {episode_count(table)} episodes per policy and load; no task is "
           "dropped. No error bars on this logarithmic axis; see ppo_vs_queue_aware.png "
           "for paired intervals.")


def plot_ppo_vs_queue_aware(results, ppo, out, caption):
    if REFERENCE not in results["policy"].unique() or not ppo:
        print("  Skipped ppo_vs_queue_aware.png: needs queue_aware and at least one PPO model")
        return
    success = paired_difference(results, "deadline_success_min", ppo)
    success[["mean", "ci95"]] *= 100  # percentage points
    unfinished = paired_difference(results, "unfinished", ppo)

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, table, label, title in [
        (left, success, "Difference in deadline success\n(percentage points)",
         "(a) Deadline success"),
        (right, unfinished, "Difference in unfinished tasks\nper episode",
         "(b) Unfinished tasks"),
    ]:
        dots(ax, table, ppo, ppo, spread=0.4)
        ax.axhline(0, color="#333333", linewidth=1)
        ax.set_ylabel(label)
        ax.set_title(title)
    left.text(0.01, 0.98, "above 0: PPO better", transform=left.transAxes,
              fontsize=8, color="#666666", va="top")
    right.text(0.01, 0.98, "above 0: PPO worse", transform=right.transAxes,
               fontsize=8, color="#666666", va="top")
    fig.suptitle(f"PPO minus queue-aware rule, paired by episode\n{caption}", fontsize=11)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(labels), loc="lower center",
               bbox_to_anchor=(0.5, 0.0), frameon=False)
    finish(fig, out / "ppo_vs_queue_aware.png",
           "Each episode compares both policies on the same trace window and tasks. "
           + episodes_note(success), rect=(0, 0.09, 1, 1))


def plot_seed_comparison(results, ppo, out, caption):
    if not ppo:
        print("  Skipped ppo_seed_comparison.png: no PPO model in this CSV")
        return
    policies = ppo + ([REFERENCE] if REFERENCE in results["policy"].unique() else [])
    success = summarise(results, "deadline_success_min")
    success[["mean", "ci95"]] *= 100
    latency = summarise(results, "completed_mean_latency_s")

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, table, label, title in [
        (left, success, "Deadline success (%)", "(a) Deadline success"),
        (right, latency, "Mean latency of completed tasks (s)", "(b) Mean latency"),
    ]:
        dots(ax, table, policies, ppo, spread=0.4)
        ax.set_ylabel(label)
        ax.set_title(title)
    right.set_ylim(bottom=0)
    fig.suptitle(f"Variation between independently trained PPO models\n{caption}",
                 fontsize=11)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(labels), loc="lower center",
               bbox_to_anchor=(0.5, 0.0), frameon=False)
    finish(fig, out / "ppo_seed_comparison.png",
           "Panel (a) does not start at 0, to show differences between seeds. In (b) "
           "intervals reaching below 0 are cut at the axis.\n"
           + episodes_note(success), rect=(0, 0.09, 1, 1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot figures from an evaluation CSV.")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--tool", choices=["speedtest", "iperf3"], default="speedtest")
    args = parser.parse_args()

    set_style()
    results = load_results(args.split, args.tool)
    policies = policy_order(results)
    ppo = [p for p in policies if p.startswith(PPO_PREFIX)]
    out = FIGURE_DIR / f"{args.split}_{args.tool}"
    out.mkdir(parents=True, exist_ok=True)
    caption = subtitle(args.split, args.tool)

    plot_deadline_success(results, policies, ppo, out, caption)
    plot_mean_latency(results, policies, ppo, out, caption)
    plot_unfinished(results, policies, ppo, out, caption)
    plot_ppo_vs_queue_aware(results, ppo, out, caption)
    plot_seed_comparison(results, ppo, out, caption)


if __name__ == "__main__":
    main()
