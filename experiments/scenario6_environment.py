"""
Scenario 6 - Sensitivity to the radio environment.
N = 10 APs, 20 floor plans. Three indoor environments, each without and with shadowing.
Question: does the ranking of the methods (greedy, SA, QAOA) depend on the propagation model?

Path-loss exponent and shadowing come from Recommendation ITU-R P.1238-3 (1.8-2 GHz rows):
  Table 2, distance power loss coefficient N_itu (alpha = N_itu / 10): commercial 22, residential 28, office 30
  Table 4, shadow fading standard deviation: commercial 10 dB, residential 8 dB, office 10 dB

Usage (from the project root):
    python experiments/scenario6_environment.py              # full run
    python experiments/scenario6_environment.py --quick      # short test, separate output folder
    python experiments/scenario6_environment.py --plot-only  # redraw the figure from the saved results
Results are written to  results/scenario6_environment/
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one thread per worker process
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]      # project root (the folder that contains qaoa/)
sys.path.insert(0, str(ROOT))
from qaoa import core  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):  # lets the Windows console print the ± sign
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------- settings
N = 10                   # number of APs
P_LIST = [1, 2, 3]       # QAOA depths
N_PLANS = 20             # number of random floor plans
RESTARTS = 20            # random initialisations of the angles
MAXITER = 1000           # COBYLA limit
SA_STEPS = 2000          # simulated annealing steps
# name: (path-loss exponent alpha, shadowing standard deviation in dB), ITU-R P.1238-3, 1.8-2 GHz
ENVIRONMENTS = {"Commercial": (2.2, 10.0), "Residential": (2.8, 8.0), "Office": (3.0, 10.0)}
SHADOWING = [0, 1]       # 0 = off, 1 = the ITU value of the environment
METHODS = ["Greedy", "SA"] + [f"QAOA p={p}" for p in P_LIST]
# methods drawn in the figure (p = 2 is in the CSV files only, to keep the figure readable)
COLORS = {"Greedy": "#f47230", "SA": "#008a17", "QAOA p=1": "#8dbcf0", "QAOA p=3": "#1f66b8"}


def make_weights(inst, alpha, sigma_db):
    """Same positions as qaoa.instances.make_instance(N, inst), with another propagation model."""
    rng = np.random.default_rng(1000 * N + inst)
    pos = core.make_floorplan(N, rng)
    return core.interference_weights(pos, alpha=alpha, shadow_sigma_db=sigma_db, rng=rng)


def run_task(task):
    """One floor plan in one environment: p = 0 runs greedy and SA, p >= 1 runs QAOA at that depth."""
    env, shadow, inst, p, restarts, maxiter = task
    alpha, sigma = ENVIRONMENTS[env]
    sigma *= shadow
    w = make_weights(inst, alpha, sigma)
    costs = core.cost_vector(w)
    W = w[np.triu_indices(N, 1)].sum()
    c_min, _ = core.brute_force(costs)

    def row(method, cost, p_opt=""):
        return dict(environment=env, alpha=alpha, sigma_db=sigma, shadowing=shadow, floor_plan=inst, method=method,
                    gap=core.optimality_gap(cost, W, c_min), approx_ratio=core.approx_ratio(cost, W, c_min),
                    p_opt=p_opt, strongest_pair_share=float(w.max() / W))

    if p == 0:
        rng = np.random.default_rng([3, N, inst])            # same seed as scenario 3
        return [row("Greedy", core.greedy(w)[0]),
                row("SA", core.simulated_annealing(w, rng, steps=SA_STEPS)[0])]
    rng = np.random.default_rng([2, N, inst, p])             # same seed as scenarios 2 to 4
    r = core.run_qaoa(w, costs, p, "cobyla", rng, restarts=restarts, maxiter=maxiter, c_min=c_min)
    return [row(f"QAOA p={p}", r["F"], r["p_opt"])]


def column(rows, env, shadow, method, key):
    """Values of one cell, ordered by floor plan."""
    return np.array([r[key] for r in rows
                     if r["environment"] == env and r["shadowing"] == shadow and r["method"] == method])


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, path):
    n_plans = len({r["floor_plan"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), dpi=200, sharey=True)
    x = np.arange(len(ENVIRONMENTS))
    for ax, shadow in zip(axes, SHADOWING):
        for k, (method, color) in enumerate(COLORS.items()):
            values = [column(rows, env, shadow, method, "gap") for env in ENVIRONMENTS]
            mean = np.array([v.mean() for v in values])
            sd = np.array([v.std(ddof=1) for v in values])
            pos = x + (k - 1.5) * 0.21
            ax.bar(pos, mean, width=0.19, color=color, label=method, zorder=2)
            ax.errorbar(pos, mean, yerr=[np.minimum(sd, mean.clip(min=0)), sd], fmt="none", ecolor="#3d3c39",
                        elinewidth=1, capsize=3, zorder=3)
            for a, v, e in zip(pos, mean, sd):               # value above the error bar
                ax.annotate(f"{abs(v):.2f}", (a, v + e), xytext=(0, 4), textcoords="offset points", ha="center",
                            fontsize=7.5, fontweight="bold", color="#1f1e1c")
        ax.set_xticks(x, [f"{env}\nα = {a}, σ = {s * shadow:g} dB" for env, (a, s) in ENVIRONMENTS.items()])
        ax.set_title("With shadowing (ITU values)" if shadow else "Without shadowing", loc="left", fontsize=10.5)
        ax.margins(y=0.1)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Optimality gap (lower is better)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, fontsize=9.5, loc="lower center", bbox_to_anchor=(0.5, 0))
    fig.suptitle("Scenario 6. Sensitivity to the radio environment", x=0.01, ha="left", fontsize=12,
                 fontweight="bold")
    fig.text(0.01, 0.905, f"N = {N} APs, mean of {n_plans} floor plans; error bars show the standard deviation. "
             "Same AP positions in every environment.", fontsize=9, color="#55544f")
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    fig.savefig(path)
    plt.close(fig)


def redraw(out):
    """Redraw the figure from per_floor_plan.csv without running anything again."""
    with open(out / "per_floor_plan.csv", encoding="utf-8") as f:
        rows = [dict(r, shadowing=int(r["shadowing"]), floor_plan=int(r["floor_plan"]), gap=float(r["gap"]))
                for r in csv.DictReader(f)]
    plot(rows, out / "gap_by_environment.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="short test: 4 floor plans, 3 restarts, maxiter 100")
    parser.add_argument("--plot-only", action="store_true", help="redraw the figure from the saved CSV file")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    n_plans, restarts, maxiter = (4, 3, 100) if args.quick else (N_PLANS, RESTARTS, MAXITER)
    out = ROOT / "results" / ("scenario6_environment_quick" if args.quick else "scenario6_environment")
    if args.plot_only:
        redraw(out)
        print(f"Figure redrawn in: {out}")
        return
    out.mkdir(parents=True, exist_ok=True)

    # longest tasks first, so that the workers finish at about the same time
    tasks = [(env, s, i, p, restarts, maxiter) for p in reversed([0] + P_LIST) for env in ENVIRONMENTS
             for s in SHADOWING for i in range(n_plans)]
    t0 = time.perf_counter()
    rows = []
    print(f"{len(tasks)} tasks on {args.workers} workers")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, job in enumerate(as_completed([pool.submit(run_task, t) for t in tasks]), 1):
            rows += job.result()
            if k % 20 == 0 or k == len(tasks):
                print(f"{k}/{len(tasks)} done, {time.perf_counter() - t0:.0f} s", flush=True)
    names = list(ENVIRONMENTS)
    rows.sort(key=lambda r: (r["shadowing"], names.index(r["environment"]), METHODS.index(r["method"]),
                             r["floor_plan"]))

    summary, wins = [], []
    for s in SHADOWING:
        for env, (alpha, sigma) in ENVIRONMENTS.items():
            base = dict(environment=env, alpha=alpha, sigma_db=sigma * s)
            for m in METHODS:
                gap, ratio = column(rows, env, s, m, "gap"), column(rows, env, s, m, "approx_ratio")
                summary.append(dict(base, method=m, gap_mean=gap.mean(), gap_std=gap.std(ddof=1),
                                    ratio_mean=ratio.mean(), ratio_std=ratio.std(ddof=1),
                                    p_opt_mean=column(rows, env, s, m, "p_opt").mean() if "QAOA" in m else ""))
            q = column(rows, env, s, "QAOA p=3", "gap")
            wins.append(dict(base, floor_plans=n_plans,
                             qaoa_p3_worse_than_greedy=int((q > column(rows, env, s, "Greedy", "gap")).sum()),
                             qaoa_p3_worse_than_sa=int((q > column(rows, env, s, "SA", "gap")).sum()),
                             strongest_pair_share=column(rows, env, s, "SA", "strongest_pair_share").mean()))

    write_csv(out / "per_floor_plan.csv", rows)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "qaoa_vs_classical.csv", wins)
    plot(rows, out / "gap_by_environment.png")
    (out / "config.txt").write_text(
        f"N = {N}\np = {P_LIST}\nfloor plans = {n_plans}\n"
        + "".join(f"{e}: alpha = {a}, sigma = 0 or {s:g} dB\n" for e, (a, s) in ENVIRONMENTS.items())
        + f"source of alpha and sigma: ITU-R P.1238-3, Tables 2 and 4, 1.8-2 GHz\n"
        f"floor-plan seed = 1000*N + inst (same positions in every environment)\n"
        f"QAOA seed = [2, N, inst, p], SA seed = [3, N, inst] (same as scenario 3)\n"
        f"COBYLA: maxiter = {maxiter}, rhobeg = 0.5, exact expectation\nrestarts = {restarts}\n"
        f"SA: {SA_STEPS} steps, T 1.0 -> 0.01\n"
        f"python = {sys.version.split()[0]}, numpy = {np.__version__}\n", encoding="utf-8")

    print(f"\nMean gap\n{'Environment':<13}{'alpha':>6}{'sigma':>7}" + "".join(f"{m:>10}" for m in METHODS))
    for s in SHADOWING:
        for env, (alpha, sigma) in ENVIRONMENTS.items():
            print(f"{env:<13}{alpha:>6}{sigma * s:>4.0f} dB"
                  + "".join(f"{abs(column(rows, env, s, m, 'gap').mean()):>10.3f}" for m in METHODS))
    print("\nQAOA p=3 against the classical methods (number of floor plans where QAOA is worse)")
    for r in wins:
        print(f"  {r['environment']:<12} sigma = {r['sigma_db']:>4.0f} dB: worse than greedy on "
              f"{r['qaoa_p3_worse_than_greedy']}/{n_plans}, worse than SA on {r['qaoa_p3_worse_than_sa']}/{n_plans}, "
              f"strongest pair = {r['strongest_pair_share']:.0%} of the interference")
    print(f"\nDone in {time.perf_counter() - t0:.0f} s. Results saved to: {out}")


if __name__ == "__main__":
    main()
