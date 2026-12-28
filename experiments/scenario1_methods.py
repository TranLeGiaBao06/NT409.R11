"""
Scenario 1 - Method comparison: random, greedy, SA, QAOA (p = 1, 2, 3), brute force.
N = 6 APs, 20 floor plans. Same seeds and optimisation budget as scenario 3, so the numbers are
identical to the N = 6 column of scenario 3.

Usage (from the project root):
    python experiments/scenario1_methods.py
Results are written to  results/scenario1_methods/
"""
import csv
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]      # project root (the folder that contains qaoa/)
sys.path.insert(0, str(ROOT))
from qaoa import core  # noqa: E402
from qaoa.instances import ALPHA, SHADOW_DB, make_instance  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):  # lets the Windows console print the ± sign
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------- settings
N = 6                   # number of APs
N_PLANS = 20            # number of random floor plans
P_LIST = [1, 2, 3]      # QAOA depths
RESTARTS = 20           # random initialisations of the angles
MAXITER = 1000          # COBYLA limit
SA_STEPS = 2000         # simulated annealing steps
OUT = ROOT / "results" / "scenario1_methods"

METHODS = ["Random", "Greedy", "SA"] + [f"QAOA p={p}" for p in P_LIST] + ["Brute force"]


def run_floor_plan(inst):
    """Run every method on the same floor plan. Returns a list of result rows."""
    _, w = make_instance(N, inst)                            # shared floor plans, seed 1000*N + inst
    costs = core.cost_vector(w)
    W = w[np.triu_indices(N, 1)].sum()
    c_min, _ = core.brute_force(costs)

    cost = {"Random": W / 2, "Greedy": core.greedy(w)[0]}
    rng = np.random.default_rng([3, N, inst])                # SA seed, same as scenario 3
    cost["SA"] = core.simulated_annealing(w, rng, steps=SA_STEPS)[0]
    p_opt = {"Random": float((costs <= c_min + 1e-9).mean())}
    for p in P_LIST:
        rng = np.random.default_rng([2, N, inst, p])         # QAOA seed, same as scenarios 2 to 4
        r = core.run_qaoa(w, costs, p, "cobyla", rng, restarts=RESTARTS, maxiter=MAXITER, c_min=c_min)
        cost[f"QAOA p={p}"], p_opt[f"QAOA p={p}"] = r["F"], r["p_opt"]
    cost["Brute force"] = c_min

    return [dict(floor_plan=inst, method=m, residual_interference=cost[m],
                 approx_ratio=core.approx_ratio(cost[m], W, c_min),
                 gap=core.optimality_gap(cost[m], W, c_min),
                 p_opt=p_opt.get(m, "")) for m in METHODS]


def write_csv(filename, rows):
    with open(OUT / filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(summary):
    names = [r["method"] for r in summary]
    mean = [r["ratio_mean"] for r in summary]
    sd = np.array([r["ratio_std"] for r in summary])
    upper = np.minimum(sd, 1 - np.array(mean)).clip(min=0)   # the ratio cannot exceed 1
    colors = ["#2a78d6" if m.startswith("QAOA") else "#a3a29c" for m in names]

    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=200)
    ax.bar(names, mean, width=0.58, color=colors, zorder=2)
    ax.errorbar(names, mean, yerr=[sd, upper], fmt="none", ecolor="#3d3c39", elinewidth=1.2, capsize=4, zorder=3)
    for i, v in enumerate(mean):
        ax.text(i, 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold",
                color="white" if names[i].startswith("QAOA") else "#1f1e1c", zorder=4)
    ax.axhline(1, color="#6b6a65", linewidth=1, linestyle="--", zorder=1)
    ax.set_ylim(0, 1.08)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Approximation ratio (1 = optimal)")
    ax.set_title(f"Scenario 1. Method comparison, N = {N} APs\n", loc="left", fontsize=12, fontweight="bold")
    ax.text(0, 1.025, f"Mean of {N_PLANS} floor plans; error bars show the standard deviation. "
            "Blue: QAOA, gray: classical.", transform=ax.transAxes, fontsize=9, color="#55544f")
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(OUT / "approx_ratio.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rows = []
    for inst in range(N_PLANS):
        rows += run_floor_plan(inst)
        print(f"floor plan {inst + 1}/{N_PLANS} done")

    summary = []
    for m in METHODS:
        group = [r for r in rows if r["method"] == m]
        ratio, gap = [np.array([r[k] for r in group]) for k in ("approx_ratio", "gap")]
        hits = [r["p_opt"] for r in group if r["p_opt"] != ""]
        summary.append(dict(method=m, ratio_mean=ratio.mean(), ratio_std=ratio.std(ddof=1),
                            gap_mean=gap.mean(), gap_std=gap.std(ddof=1),
                            p_opt_mean=np.mean(hits) if hits else ""))

    write_csv("per_floor_plan.csv", rows)
    write_csv("summary.csv", summary)
    plot(summary)
    (OUT / "config.txt").write_text(
        f"N = {N}\nfloor plans = {N_PLANS}\nfloor-plan seed = 1000*N + inst\nQAOA seed = [2, N, inst, p]\nSA seed = [3, N, inst]\n"
        f"alpha = {ALPHA}, shadowing = {SHADOW_DB} dB\np = {P_LIST}\nCOBYLA: maxiter = {MAXITER}, rhobeg = 0.5\n"
        f"restarts = {RESTARTS}\nSA: {SA_STEPS} steps, T 1.0 -> 0.01\n"
        f"python = {sys.version.split()[0]}, numpy = {np.__version__}\n", encoding="utf-8")

    print(f"\n{'Method':<12}{'Approx. ratio':>18}{'Gap':>18}{'P_opt':>10}")
    for r in summary:
        pt = f"{r['p_opt_mean']:.2%}" if r["p_opt_mean"] != "" else "-"
        print(f"{r['method']:<12}{r['ratio_mean']:>10.3f} ± {r['ratio_std']:.3f}"
              f"{r['gap_mean']:>10.3f} ± {r['gap_std']:.3f}{pt:>10}")
    print(f"\nDone in {time.perf_counter() - t0:.0f} s. Results saved to: {OUT}")


if __name__ == "__main__":
    main()