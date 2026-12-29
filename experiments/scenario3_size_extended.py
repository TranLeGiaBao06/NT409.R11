"""
Scenario 3, extended - Larger networks: N = 14 and 16 APs.
Only the new sizes are computed. N = 6 to 12 are read from results/scenario3_size/ (run scenario3_size.py
first), so the original results are neither recomputed nor changed. Same methods, seeds and budget.

The run takes long. Every finished task is saved at once, so it can be stopped with Ctrl+C and continued
later with the same command.

Usage (from the project root):
    python experiments/scenario3_size_extended.py              # full run, or continue a stopped run
    python experiments/scenario3_size_extended.py --quick      # short test, separate output folder
    python experiments/scenario3_size_extended.py --plot-only  # redraw the figure from the saved results
Results are written to  results/scenario3_size_extended/
"""
import argparse
import csv
import os
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scenario3_size as base  # noqa: E402  (also sets one thread per worker and the project path)
import numpy as np  # noqa: E402

# ---------------------------------------------------------------- settings
OLD_SIZES = [6, 8, 10, 12]    # read from results/scenario3_size/
NEW_SIZES = [14, 16]          # computed here
FIELDS = ["N", "floor_plan", "method", "approx_ratio", "gap", "p_opt"]


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        return [dict(N=int(r["N"]), floor_plan=int(r["floor_plan"]), method=r["method"],
                     approx_ratio=float(r["approx_ratio"]), gap=float(r["gap"]),
                     p_opt=float(r["p_opt"]) if r["p_opt"] else "") for r in csv.DictReader(f)]


def task_key(row):
    """(N, floor plan, p) of the task that produced this row; p = 0 is greedy and SA."""
    return row["N"], row["floor_plan"], int(row["method"][-1]) if row["method"].startswith("QAOA") else 0


def ignore_ctrl_c():
    """Runs in every worker: only the main process reacts to Ctrl+C."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def run_new_sizes(partial, tasks, workers):
    """Run the tasks that are not in the partial file yet and append each result as soon as it is ready."""
    done = {task_key(r) for r in read_rows(partial)} if partial.exists() else set()
    todo = [t for t in tasks if t[:3] not in done]
    print(f"{len(tasks)} tasks, {len(tasks) - len(todo)} already done, {len(todo)} to run on {workers} workers")
    if not todo:
        return
    is_new = not partial.exists()
    t0 = time.perf_counter()
    with open(partial, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
        pool = ProcessPoolExecutor(max_workers=workers, initializer=ignore_ctrl_c)
        try:
            jobs = {pool.submit(base.run_task, t): t for t in todo}
            for k, job in enumerate(as_completed(jobs), 1):
                writer.writerows(job.result())
                f.flush()
                n, inst, p = jobs[job][:3]
                name = f"QAOA p={p}" if p else "greedy and SA"
                print(f"{k}/{len(todo)} done, {(time.perf_counter() - t0) / 60:.1f} min "
                      f"(N = {n}, floor plan {inst + 1}, {name})", flush=True)
        except KeyboardInterrupt:
            f.flush()
            print("\nStopped. Finished tasks are saved; run the same command again to continue.", flush=True)
            for worker in list(pool._processes.values()):    # do not wait for the unfinished tasks
                worker.terminate()
            os._exit(1)
        pool.shutdown()


def summarise(rows, sizes):
    summary = []
    for n in sizes:
        for m in base.METHODS:
            gap, ratio = base.column(rows, n, m, "gap"), base.column(rows, n, m, "approx_ratio")
            p_opt = base.column(rows, n, m, "p_opt").mean() if m.startswith("QAOA") else ""
            summary.append(dict(N=n, method=m, gap_mean=gap.mean(), gap_std=gap.std(ddof=1),
                                ratio_mean=ratio.mean(), ratio_std=ratio.std(ddof=1), p_opt_mean=p_opt,
                                p_opt_vs_random=p_opt / (2 / 2 ** n) if p_opt != "" else ""))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="short test: 4 floor plans, 1 restart, maxiter 20")
    parser.add_argument("--plot-only", action="store_true", help="redraw the figure from the saved CSV file")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    n_plans, restarts, maxiter = (4, 1, 20) if args.quick else (base.N_PLANS, base.RESTARTS, base.MAXITER)
    suffix = "_quick" if args.quick else ""
    old_file = base.ROOT / "results" / f"scenario3_size{suffix}" / "per_floor_plan.csv"
    out = base.ROOT / "results" / f"scenario3_size_extended{suffix}"
    sizes = OLD_SIZES + NEW_SIZES
    base.N_LIST = sizes                                      # sizes drawn by base.plot
    figure = out / "gap_and_popt_vs_size_extended.png"

    if args.plot_only:
        base.plot(read_rows(out / "per_floor_plan.csv"), figure, n_plans)
        print(f"Figure redrawn: {figure}")
        return
    if not old_file.exists():
        sys.exit(f"Missing {old_file}\nRun first: python experiments/scenario3_size.py{' --quick' if args.quick else ''}")
    out.mkdir(parents=True, exist_ok=True)

    # longest tasks first, so that the workers finish at about the same time
    tasks = [(n, i, p, restarts, maxiter) for n in reversed(NEW_SIZES) for p in reversed([0] + base.P_LIST)
             for i in range(n_plans)]
    partial = out / "new_sizes.csv"
    run_new_sizes(partial, tasks, args.workers)

    rows = [r for r in read_rows(old_file) if r["N"] in OLD_SIZES] + read_rows(partial)
    rows.sort(key=lambda r: (r["N"], base.METHODS.index(r["method"]), r["floor_plan"]))
    summary = summarise(rows, sizes)
    base.write_csv(out / "per_floor_plan.csv", rows)
    base.write_csv(out / "summary.csv", summary)
    base.plot(rows, figure, n_plans)
    (out / "config.txt").write_text(
        f"computed here: N = {NEW_SIZES}\nread from {old_file.parent.name}: N = {OLD_SIZES}\np = {base.P_LIST}\n"
        f"floor plans = {n_plans} per N\nfloor-plan seed = 1000*N + inst\n"
        f"QAOA seed = [2, N, inst, p], SA seed = [3, N, inst] (same rule as scenario 3)\n"
        f"alpha = {base.ALPHA}, shadowing = {base.SHADOW_DB} dB\n"
        f"COBYLA: maxiter = {maxiter}, rhobeg = 0.5, exact expectation\nrestarts = {restarts}\n"
        f"SA: {base.SA_STEPS} steps, T 1.0 -> 0.01\n"
        f"python = {sys.version.split()[0]}, numpy = {np.__version__}\n", encoding="utf-8")

    print(f"\n{'N':>3}  {'Method':<10}{'Gap':>16}{'Approx. ratio':>17}{'P_opt':>10}{'vs random':>11}")
    for r in summary:
        extra = f"{r['p_opt_mean']:>10.3%}{r['p_opt_vs_random']:>10.1f}x" if r["p_opt_mean"] != "" else f"{'-':>10}{'-':>11}"
        print(f"{r['N']:>3}  {r['method']:<10}{abs(r['gap_mean']):>8.3f} ± {r['gap_std']:.3f}{r['ratio_mean']:>9.3f} ± "
              f"{r['ratio_std']:.3f}{extra}")
    print(f"\nResults saved to: {out}")


if __name__ == "__main__":
    main()
