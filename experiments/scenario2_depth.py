"""
Scenario 2 - Effect of the QAOA depth p.
N = 10 and 12 APs, p = 1, 2, 3, 20 floor plans, exact expectation, COBYLA.
Large optimisation budget (20 restarts, maxiter 1000), so that a deep circuit is not
penalised just because its optimiser ran out of evaluations.

Usage (from the project root):
    python experiments/scenario2_depth.py            # full run
    python experiments/scenario2_depth.py --quick    # short test, separate output folder
Results are written to  results/scenario2_depth/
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
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]      # project root (the folder that contains qaoa/)
sys.path.insert(0, str(ROOT))
from qaoa import core  # noqa: E402
from qaoa.instances import ALPHA, SHADOW_DB, make_instance  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):  # lets the Windows console print the ± sign
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------- settings
N_LIST = [10, 12]       # numbers of APs
P_LIST = [1, 2, 3]      # QAOA depths
N_PLANS = 20            # number of random floor plans per N
RESTARTS = 20           # random initialisations of the angles
MAXITER = 1000          # COBYLA limit
COLORS = {10: "#257de0", 12: "#f47230"}


def run_task(task):
    """Optimise QAOA at one depth on one floor plan. Returns one result row."""
    n, inst, p, restarts, maxiter = task
    _, w = make_instance(n, inst)                            # shared floor plans, seed 1000*N + inst
    costs = core.cost_vector(w)
    W = w[np.triu_indices(n, 1)].sum()
    c_min, _ = core.brute_force(costs)
    rng = np.random.default_rng([2, n, inst, p])             # algorithm seed: (scenario, N, inst, p)
    r = core.run_qaoa(w, costs, p, "cobyla", rng, restarts=restarts, maxiter=maxiter, c_min=c_min)
    hit = np.mean([len(t) >= maxiter for t in r["traces"]])
    return dict(N=n, floor_plan=inst, p=p, approx_ratio=core.approx_ratio(r["F"], W, c_min),
                gap=core.optimality_gap(r["F"], W, c_min), p_opt=r["p_opt"],
                circuit_evaluations=r["nfev"], share_hitting_maxiter=hit)


def column(rows, n, p, key):
    """Values of one cell (N, p), ordered by floor plan."""
    return np.array([r[key] for r in rows if r["N"] == n and r["p"] == p])


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, path, n_plans):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), dpi=200)
    panels = [("gap", 1, "Optimality gap (0 = optimal, 1 = random)", "Gap: lower is better"),
              ("p_opt", 100, "Probability of an optimal assignment (%)", "P_opt: higher is better")]
    for ax, (key, scale, ylabel, title) in zip(axes, panels):
        for k, n in enumerate(N_LIST):
            x = np.array(P_LIST) + (k - 0.5) * 0.06          # small shift so the error bars do not overlap
            values = [column(rows, n, p, key) * scale for p in P_LIST]
            mean = np.array([v.mean() for v in values])
            sd = np.array([v.std(ddof=1) for v in values])
            ax.errorbar(x, mean, yerr=[np.minimum(sd, mean), sd], color=COLORS[n], marker="o", markersize=7,
                        linewidth=2, elinewidth=1, capsize=3, label=f"N = {n}")
        ax.set_xticks(P_LIST)
        ax.set_xlim(P_LIST[0] - 0.3, P_LIST[-1] + 0.3)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("QAOA depth p")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
        ax.legend(frameon=False, loc="upper right" if key == "gap" else "upper left")
    fig.suptitle("Scenario 2. Effect of the QAOA depth", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.905, f"Mean of {n_plans} floor plans; error bars show the standard deviation.",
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
    out = ROOT / "results" / ("scenario2_depth_quick" if args.quick else "scenario2_depth")
    out.mkdir(parents=True, exist_ok=True)

    # longest tasks first, so that the workers finish at about the same time
    tasks = [(n, i, p, restarts, maxiter) for n in reversed(N_LIST) for p in reversed(P_LIST) for i in range(n_plans)]
    t0 = time.perf_counter()
    rows = []
    print(f"{len(tasks)} tasks on {args.workers} workers")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, job in enumerate(as_completed([pool.submit(run_task, t) for t in tasks]), 1):
            rows.append(job.result())
            if k % 10 == 0 or k == len(tasks):
                print(f"{k}/{len(tasks)} done, {time.perf_counter() - t0:.0f} s", flush=True)
    rows.sort(key=lambda r: (r["N"], r["p"], r["floor_plan"]))

    summary = []
    for n in N_LIST:
        for p in P_LIST:
            cell = {k: column(rows, n, p, k) for k in ("gap", "approx_ratio", "p_opt", "share_hitting_maxiter")}
            summary.append(dict(N=n, p=p, gap_mean=cell["gap"].mean(), gap_std=cell["gap"].std(ddof=1),
                                ratio_mean=cell["approx_ratio"].mean(), ratio_std=cell["approx_ratio"].std(ddof=1),
                                p_opt_mean=cell["p_opt"].mean(), p_opt_std=cell["p_opt"].std(ddof=1),
                                share_hitting_maxiter=cell["share_hitting_maxiter"].mean()))

    # paired comparison of two depths on the same floor plans
    paired = []
    for n in N_LIST:
        for a, b in [(1, 2), (1, 3), (2, 3)]:
            ga, gb = column(rows, n, a, "gap"), column(rows, n, b, "gap")
            paired.append(dict(N=n, comparison=f"p={b} vs p={a}", deeper_better=int((gb < ga).sum()),
                               deeper_worse=int((gb > ga).sum()), mean_gap_change=(gb - ga).mean(),
                               wilcoxon_p=wilcoxon(ga, gb).pvalue))

    write_csv(out / "per_floor_plan.csv", rows)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "paired_tests.csv", paired)
    plot(rows, out / "gap_and_popt_vs_depth.png", n_plans)
    (out / "config.txt").write_text(
        f"N = {N_LIST}\np = {P_LIST}\nfloor plans = {n_plans} per N\nfloor-plan seed = 1000*N + inst\n"
        f"algorithm seed = [2, N, inst, p]\nalpha = {ALPHA}, shadowing = {SHADOW_DB} dB\n"
        f"COBYLA: maxiter = {maxiter}, rhobeg = 0.5, exact expectation\nrestarts = {restarts}\n"
        f"python = {sys.version.split()[0]}, numpy = {np.__version__}\n", encoding="utf-8")

    print(f"\n{'N':>3}{'p':>3}{'Gap':>17}{'Approx. ratio':>17}{'P_opt':>8}{'hit maxiter':>13}")
    for r in summary:
        print(f"{r['N']:>3}{r['p']:>3}{r['gap_mean']:>9.3f} ± {r['gap_std']:.3f}{r['ratio_mean']:>9.3f} ± "
              f"{r['ratio_std']:.3f}{r['p_opt_mean']:>8.2%}{r['share_hitting_maxiter']:>13.0%}")
    print("\nPaired comparison of the gap on the same floor plans")
    for r in paired:
        print(f"  N={r['N']}  {r['comparison']}: better on {r['deeper_better']}, worse on {r['deeper_worse']}, "
              f"mean change {r['mean_gap_change']:+.3f}, Wilcoxon p = {r['wilcoxon_p']:.2g}")
    print(f"\nDone in {time.perf_counter() - t0:.0f} s. Results saved to: {out}")


if __name__ == "__main__":
    main()
