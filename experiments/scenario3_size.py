"""
Scenario 3 - Effect of the network size N.
N = 6, 8, 10, 12 APs on the same 60 x 40 m floor (more APs = denser network), 20 floor plans per N.
Methods: greedy, SA, QAOA p = 1, 2, 3 (exact expectation, COBYLA).
Same optimisation budget and same seeds as scenario 2, so N = 10 and 12 give the same QAOA numbers.

Usage (from the project root):
    python experiments/scenario3_size.py            # full run
    python experiments/scenario3_size.py --quick    # short test, separate output folder
Results are written to  results/scenario3_size/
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
from qaoa.instances import ALPHA, SHADOW_DB, make_instance  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):  # lets the Windows console print the ± sign
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------- settings
N_LIST = [6, 8, 10, 12]  # numbers of APs
P_LIST = [1, 2, 3]       # QAOA depths
N_PLANS = 20             # number of random floor plans per N
RESTARTS = 20            # random initialisations of the angles
MAXITER = 1000           # COBYLA limit
SA_STEPS = 2000          # simulated annealing steps
METHODS = ["Greedy", "SA"] + [f"QAOA p={p}" for p in P_LIST]
# methods drawn in the figure (p = 2 is in the CSV files only, to keep the figure readable)
STYLE = {"Greedy": ("#f47230", "s"), "SA": ("#008a17", "^"),
         "QAOA p=1": ("#8dbcf0", "o"), "QAOA p=3": ("#1f66b8", "o")}


def run_task(task):
    """One method group on one floor plan: p = 0 runs greedy and SA, p >= 1 runs QAOA at that depth."""
    n, inst, p, restarts, maxiter = task
    _, w = make_instance(n, inst)                            # shared floor plans, seed 1000*N + inst
    costs = core.cost_vector(w)
    W = w[np.triu_indices(n, 1)].sum()
    c_min, _ = core.brute_force(costs)

    def row(method, cost, p_opt=""):
        return dict(N=n, floor_plan=inst, method=method, approx_ratio=core.approx_ratio(cost, W, c_min),
                    gap=core.optimality_gap(cost, W, c_min), p_opt=p_opt)

    if p == 0:
        rng = np.random.default_rng([3, n, inst])
        return [row("Greedy", core.greedy(w)[0]),
                row("SA", core.simulated_annealing(w, rng, steps=SA_STEPS)[0])]
    rng = np.random.default_rng([2, n, inst, p])             # same seed as scenario 2
    r = core.run_qaoa(w, costs, p, "cobyla", rng, restarts=restarts, maxiter=maxiter, c_min=c_min)
    return [row(f"QAOA p={p}", r["F"], r["p_opt"])]


def column(rows, n, method, key):
    return np.array([r[key] for r in rows if r["N"] == n and r["method"] == method])


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, path, n_plans):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.7), dpi=200)
    x = np.array(N_LIST, dtype=float)

    for k, (method, (color, marker)) in enumerate(STYLE.items()):
        values = [column(rows, n, method, "gap") for n in N_LIST]
        mean = np.array([v.mean() for v in values])
        sd = np.array([v.std(ddof=1) for v in values])
        left.errorbar(x + (k - 1.5) * 0.12, mean, yerr=[np.minimum(sd, mean.clip(min=0)), sd], color=color,
                      marker=marker, markersize=7, linewidth=2, elinewidth=1, capsize=3, label=method)
        if method.startswith("QAOA"):
            right.plot(x, [column(rows, n, method, "p_opt").mean() * 100 for n in N_LIST],
                       color=color, marker=marker, markersize=7, linewidth=2, label=method)
    right.plot(x, 100 * 2 / 2.0 ** x, color="#6b6a65", linestyle="--", marker="D", markersize=5,
               linewidth=1.5, label="Random guess")

    left.set_ylim(bottom=0)
    left.set_ylabel("Optimality gap (0 = optimal, 1 = random)")
    left.set_title("Gap: lower is better", loc="left", fontsize=10.5)
    right.set_yscale("log")
    right.yaxis.set_major_formatter(lambda v, _: f"{v:g}%")
    right.set_ylabel("Probability of an optimal assignment (log scale)")
    right.set_title("P_opt: higher is better", loc="left", fontsize=10.5)
    for ax in (left, right):
        ax.set_xticks(N_LIST)
        ax.set_xlim(N_LIST[0] - 0.6, N_LIST[-1] + 0.6)
        ax.set_xlabel("Number of APs, N")
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, which="both")
        ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.suptitle("Scenario 3. Effect of the network size", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.91, f"Mean of {n_plans} floor plans per N. Error bars (left) show the standard deviation.",
             fontsize=9, color="#55544f")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="short test: 4 floor plans, 3 restarts, maxiter 100")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    n_plans, restarts, maxiter = (4, 3, 100) if args.quick else (N_PLANS, RESTARTS, MAXITER)
    out = ROOT / "results" / ("scenario3_size_quick" if args.quick else "scenario3_size")
    out.mkdir(parents=True, exist_ok=True)

    # longest tasks first, so that the workers finish at about the same time
    tasks = [(n, i, p, restarts, maxiter) for n in reversed(N_LIST) for p in reversed([0] + P_LIST)
             for i in range(n_plans)]
    t0 = time.perf_counter()
    rows = []
    print(f"{len(tasks)} tasks on {args.workers} workers")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, job in enumerate(as_completed([pool.submit(run_task, t) for t in tasks]), 1):
            rows += job.result()
            if k % 20 == 0 or k == len(tasks):
                print(f"{k}/{len(tasks)} done, {time.perf_counter() - t0:.0f} s", flush=True)
    rows.sort(key=lambda r: (r["N"], METHODS.index(r["method"]), r["floor_plan"]))

    summary = []
    for n in N_LIST:
        for m in METHODS:
            gap, ratio = column(rows, n, m, "gap"), column(rows, n, m, "approx_ratio")
            qaoa = m.startswith("QAOA")
            p_opt = column(rows, n, m, "p_opt").mean() if qaoa else ""
            summary.append(dict(N=n, method=m, gap_mean=gap.mean(), gap_std=gap.std(ddof=1),
                                ratio_mean=ratio.mean(), ratio_std=ratio.std(ddof=1), p_opt_mean=p_opt,
                                p_opt_vs_random=p_opt / (2 / 2 ** n) if qaoa else ""))

    write_csv(out / "per_floor_plan.csv", rows)
    write_csv(out / "summary.csv", summary)
    plot(rows, out / "gap_and_popt_vs_size.png", n_plans)
    (out / "config.txt").write_text(
        f"N = {N_LIST}\np = {P_LIST}\nfloor plans = {n_plans} per N\nfloor-plan seed = 1000*N + inst\n"
        f"QAOA seed = [2, N, inst, p] (same as scenario 2)\nSA seed = [3, N, inst]\n"
        f"alpha = {ALPHA}, shadowing = {SHADOW_DB} dB\n"
        f"COBYLA: maxiter = {maxiter}, rhobeg = 0.5, exact expectation\nrestarts = {restarts}\n"
        f"SA: {SA_STEPS} steps, T 1.0 -> 0.01\n"
        f"python = {sys.version.split()[0]}, numpy = {np.__version__}\n", encoding="utf-8")

    print(f"\n{'N':>3}  {'Method':<10}{'Gap':>16}{'Approx. ratio':>17}{'P_opt':>9}{'vs random':>11}")
    for r in summary:
        extra = f"{r['p_opt_mean']:>9.2%}{r['p_opt_vs_random']:>10.1f}x" if r["p_opt_mean"] != "" else f"{'-':>9}{'-':>11}"
        print(f"{r['N']:>3}  {r['method']:<10}{abs(r['gap_mean']):>8.3f} ± {r['gap_std']:.3f}{r['ratio_mean']:>9.3f} ± "
              f"{r['ratio_std']:.3f}{extra}")
    print(f"\nDone in {time.perf_counter() - t0:.0f} s. Results saved to: {out}")


if __name__ == "__main__":
    main()
