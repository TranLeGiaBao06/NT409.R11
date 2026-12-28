"""
Scenario 5 - Optimiser (COBYLA vs SPSA) and number of shots.
N = 10 APs, p = 2, 20 floor plans, 10 random starting points per floor plan.

The optimiser sees the cost estimated from 100, 1024 or 4000 measurements per circuit evaluation, or the
exact expectation. Both optimisers start from the same angles and may use at most 200 circuit evaluations.
The final angles are always scored with the exact expectation, so that the scores are comparable.

Usage (from the project root):
    python experiments/scenario5_optimizers.py              # full run
    python experiments/scenario5_optimizers.py --quick      # short test, separate output folder
    python experiments/scenario5_optimizers.py --plot-only  # redraw the figures from the saved results
Results are written to  results/scenario5_optimizers/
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
N, P = 10, 2
N_PLANS = 20                      # number of random floor plans
STARTS = 10                       # random starting points per floor plan
SHOTS_LIST = [100, 1024, 4000, 0]  # shots per circuit evaluation; 0 = exact expectation
BUDGET = 200                      # maximum number of circuit evaluations per optimisation
SPSA_ITER = (BUDGET - 10) // 2    # SPSA: 10 calibration calls + 2 calls per iteration
OPTIMIZERS = ["COBYLA", "SPSA"]
STYLE = {"COBYLA": ("#257de0", "o"), "SPSA": ("#d1481a", "^")}


def shots_label(shots):
    return f"{shots} shots" if shots else "Exact"


class RecordingObjective(core.Objective):
    """core.Objective that also remembers the angles of every call."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tried = []

    def __call__(self, params):
        self.tried.append(np.array(params, dtype=float))
        return super().__call__(params)


def run_task(task):
    """All starting points of one (floor plan, optimiser, shots). Returns final scores and gap curves."""
    inst, optimizer, shots, starts = task
    _, w = make_instance(N, inst)                            # shared floor plans, seed 1000*N + inst
    costs = core.cost_vector(w)
    W = w[np.triu_indices(N, 1)].sum()
    c_min, _ = core.brute_force(costs)
    rows, curves = [], []
    for start in range(starts):
        rng0 = np.random.default_rng([5, N, inst, start])    # the same start for both optimisers
        x0 = np.concatenate([rng0.uniform(0, 1.0, P), rng0.uniform(0, np.pi / 2, P)])
        rng = np.random.default_rng([5, N, inst, start, shots, OPTIMIZERS.index(optimizer)])
        obj = RecordingObjective(costs, N, P, W, rng, shots=shots or None)
        if optimizer == "COBYLA":
            x = core.run_cobyla(obj, x0, maxiter=BUDGET)
        else:
            x = core.run_spsa(obj, x0, rng, maxiter=SPSA_ITER)
        final, probs = core.qaoa_expectation(costs, N, x, P)
        gap = core.optimality_gap(final, W, c_min)
        rows.append(dict(floor_plan=inst, start=start, optimizer=optimizer, shots=shots, gap=gap,
                         p_opt=float(probs[costs <= c_min + 1e-9].sum()), circuit_evaluations=obj.nfev))
        # Exact gap of the current angles at each call; after an early stop the final gap is kept.
        # SPSA evaluates pairs x + d, x - d around its current angles x, so x is the midpoint of the pair.
        current = np.array(obj.tried)
        if optimizer == "SPSA":
            current = np.repeat((current[0::2] + current[1::2]) / 2, 2, axis=0)
        curve = np.full(BUDGET, gap)
        for k, angles in enumerate(current[:BUDGET]):
            curve[k] = core.optimality_gap(core.qaoa_expectation(costs, N, angles, P)[0], W, c_min)
        curves.append(curve)
    return optimizer, shots, rows, np.mean(curves, axis=0)


def per_plan(rows, optimizer, shots, how):
    """One value per floor plan: the mean ('mean') or the best ('best') gap over the starting points."""
    plans = sorted({r["floor_plan"] for r in rows})
    f = np.mean if how == "mean" else np.min
    return np.array([f([r["gap"] for r in rows if r["floor_plan"] == i and r["optimizer"] == optimizer
                        and r["shots"] == shots]) for i in plans])


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def clean(ax):
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)


def plot_convergence(curves, path, n_plans, starts):
    fig, axes = plt.subplots(1, len(SHOTS_LIST), figsize=(12, 4.3), dpi=200, sharey=True)
    calls = np.arange(1, BUDGET + 1)
    for ax, shots in zip(axes, SHOTS_LIST):
        for optimizer in OPTIMIZERS:
            ax.plot(calls, curves[f"{optimizer}_{shots}"], color=STYLE[optimizer][0], linewidth=2, label=optimizer)
        ax.set_title(shots_label(shots), loc="left", fontsize=10.5)
        ax.set_xlabel("Circuit evaluations")
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, BUDGET)
        clean(ax)
    axes[0].set_ylabel("Optimality gap (lower is better)")
    axes[-1].legend(frameon=False, loc="lower left")
    fig.suptitle("Scenario 5. Convergence of COBYLA and SPSA", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.895, f"Exact gap of the current angles, mean of {n_plans} floor plans x {starts} "
             f"starts. N = {N}, p = {P}.", fontsize=9, color="#55544f")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(path)
    plt.close(fig)


def plot_final(rows, path, n_plans, starts):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=200, sharey=True)
    x = np.arange(len(SHOTS_LIST))
    for ax, how, title in ((axes[0], "mean", f"Average of the {starts} starts"),
                           (axes[1], "best", f"Best of the {starts} starts")):
        for k, optimizer in enumerate(OPTIMIZERS):
            values = [per_plan(rows, optimizer, s, how) for s in SHOTS_LIST]
            mean = np.array([v.mean() for v in values])
            sd = np.array([v.std(ddof=1) for v in values])
            color, marker = STYLE[optimizer]
            ax.errorbar(x + (k - 0.5) * 0.08, mean, yerr=[np.minimum(sd, mean), sd], color=color, marker=marker,
                        markersize=7, linewidth=2, elinewidth=1, capsize=3, label=optimizer)
        ax.set_xticks(x, [str(s) if s else "Exact" for s in SHOTS_LIST])
        ax.set_xlabel("Shots per circuit evaluation")
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_ylim(bottom=0)
        clean(ax)
    axes[0].set_ylabel("Final optimality gap (lower is better)")
    axes[1].legend(frameon=False, loc="lower left")
    fig.suptitle("Scenario 5. Final gap against the number of shots", x=0.01, ha="left", fontsize=12,
                 fontweight="bold")
    fig.text(0.01, 0.9, f"Mean of {n_plans} floor plans; error bars show the standard deviation. N = {N}, p = {P}, "
             f"at most {BUDGET} circuit evaluations.", fontsize=9, color="#55544f")
    fig.tight_layout(rect=(0, 0, 1, 0.915))
    fig.savefig(path)
    plt.close(fig)


def redraw(out):
    """Redraw both figures from the CSV files without running anything again."""
    with open(out / "per_run.csv", encoding="utf-8") as f:
        rows = [dict(r, floor_plan=int(r["floor_plan"]), start=int(r["start"]), shots=int(r["shots"]),
                     gap=float(r["gap"])) for r in csv.DictReader(f)]
    with open(out / "convergence.csv", encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    curves = {k: np.array([float(r[k]) for r in table]) for k in table[0] if k != "call"}
    draw(out, rows, curves)


def draw(out, rows, curves):
    n_plans, starts = len({r["floor_plan"] for r in rows}), len({r["start"] for r in rows})
    plot_convergence(curves, out / "convergence.png", n_plans, starts)
    plot_final(rows, out / "final_gap_vs_shots.png", n_plans, starts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="short test: 4 floor plans, 3 starts")
    parser.add_argument("--plot-only", action="store_true", help="redraw the figures from the saved CSV files")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    n_plans, starts = (4, 3) if args.quick else (N_PLANS, STARTS)
    out = ROOT / "results" / ("scenario5_optimizers_quick" if args.quick else "scenario5_optimizers")
    if args.plot_only:
        redraw(out)
        print(f"Figures redrawn in: {out}")
        return
    out.mkdir(parents=True, exist_ok=True)

    tasks = [(i, o, s, starts) for s in SHOTS_LIST for o in OPTIMIZERS for i in range(n_plans)]
    t0 = time.perf_counter()
    rows, collected = [], {}
    print(f"{len(tasks)} tasks on {args.workers} workers")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, job in enumerate(as_completed([pool.submit(run_task, t) for t in tasks]), 1):
            optimizer, shots, new_rows, curve = job.result()
            rows += new_rows
            collected.setdefault(f"{optimizer}_{shots}", []).append(curve)
            if k % 20 == 0 or k == len(tasks):
                print(f"{k}/{len(tasks)} done, {time.perf_counter() - t0:.0f} s", flush=True)
    order = {s: i for i, s in enumerate(SHOTS_LIST)}
    rows.sort(key=lambda r: (order[r["shots"]], r["optimizer"], r["floor_plan"], r["start"]))
    curves = {f"{o}_{s}": np.mean(collected[f"{o}_{s}"], axis=0) for s in SHOTS_LIST for o in OPTIMIZERS}

    summary, paired = [], []
    for s in SHOTS_LIST:
        for o in OPTIMIZERS:
            mean, best = per_plan(rows, o, s, "mean"), per_plan(rows, o, s, "best")
            cell = [r for r in rows if r["optimizer"] == o and r["shots"] == s]
            summary.append(dict(shots=s or "exact", optimizer=o, gap_mean=mean.mean(), gap_std=mean.std(ddof=1),
                                best_gap_mean=best.mean(), best_gap_std=best.std(ddof=1),
                                p_opt_mean=np.mean([r["p_opt"] for r in cell]),
                                circuit_evaluations_mean=np.mean([r["circuit_evaluations"] for r in cell])))
        for how in ("mean", "best"):                         # paired: same floor plans, same starts
            c, p = per_plan(rows, "COBYLA", s, how), per_plan(rows, "SPSA", s, how)
            paired.append(dict(shots=s or "exact", score=how, cobyla_better=int((c < p).sum()),
                               spsa_better=int((p < c).sum()), mean_difference_spsa_minus_cobyla=(p - c).mean(),
                               wilcoxon_p=wilcoxon(c, p).pvalue))

    write_csv(out / "per_run.csv", rows)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "paired_tests.csv", paired)
    write_csv(out / "convergence.csv", [dict(call=k + 1, **{key: c[k] for key, c in curves.items()})
                                        for k in range(BUDGET)])
    draw(out, rows, curves)
    (out / "config.txt").write_text(
        f"N = {N}\np = {P}\nfloor plans = {n_plans}\nstarts per floor plan = {starts}\n"
        f"shots per circuit evaluation = {[s or 'exact' for s in SHOTS_LIST]}\n"
        f"budget = at most {BUDGET} circuit evaluations per optimisation\n"
        f"COBYLA: maxiter = {BUDGET}, rhobeg = 0.5\n"
        f"SPSA: {SPSA_ITER} iterations x 2 calls + 10 calibration calls, c = 0.15, alpha = 0.602, gamma = 0.101\n"
        f"floor-plan seed = 1000*N + inst\nstart seed = [5, N, inst, start] (same for both optimisers)\n"
        f"run seed = [5, N, inst, start, shots, optimiser]\nfinal angles scored with the exact expectation\n"
        f"alpha = {ALPHA}, shadowing = {SHADOW_DB} dB\n"
        f"python = {sys.version.split()[0]}, numpy = {np.__version__}\n", encoding="utf-8")

    print(f"\n{'Shots':>6}  {'Optimiser':<10}{'Gap (all starts)':>18}{'Gap (best start)':>18}{'P_opt':>8}{'Calls':>7}")
    for r in summary:
        print(f"{r['shots']:>6}  {r['optimizer']:<10}{r['gap_mean']:>10.3f} ± {r['gap_std']:.3f}"
              f"{r['best_gap_mean']:>10.3f} ± {r['best_gap_std']:.3f}{r['p_opt_mean']:>8.2%}"
              f"{r['circuit_evaluations_mean']:>7.0f}")
    print("\nPaired comparison on the same floor plans")
    for r in paired:
        print(f"  {r['shots']:>6} shots, {r['score']:<4} of starts: COBYLA better on {r['cobyla_better']}, SPSA better on "
              f"{r['spsa_better']}, Wilcoxon p = {r['wilcoxon_p']:.2g}")
    print(f"\nDone in {time.perf_counter() - t0:.0f} s. Results saved to: {out}")


if __name__ == "__main__":
    main()
