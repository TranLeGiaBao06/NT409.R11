"""
Exp D: QAOA under depolarizing gate noise (qiskit-aer density-matrix simulation).

  N in {8, 10}, p in {1, 2, 3}. Noise: 1-qubit gates (h, rx) 0.1 %, 2-qubit gate (rzz) 1 %.
  Three variants per (N, floor plan, p), all scored by the gap G of <H_C>:
    noiseless          best of 5 COBYLA restarts, ideal simulator (reference)
    noisy (reuse)      the SAME noiseless-optimal angles, evaluated on the noisy device
    noisy (re-opt)     COBYLA run on the noisy objective, warm-started from those angles
                       (100 iterations, 1 start: each noisy evaluation costs up to 0.5 s)

Writes  results/exp_d_noise_raw.csv, results/fig5_noise.png, and appends rows to
results/summary.csv (rows tagged "[noiseless]" / "[noisy reuse]" / "[noisy re-opt]";
re-running replaces them; re-running run_experiments.py regenerates summary.csv without them).

Usage:  python -m experiments.run_noise            (5 floor plans per N, took 37 min on this machine)
        python -m experiments.run_noise --quick    (2 floor plans per N, ~8 min)
        python -m experiments.run_noise --n-inst K (K floor plans per N)
        python -m experiments.run_noise --reuse-only (20 plans for [noiseless] and [noisy reuse]; re-opt rows kept at 5)
        python -m experiments.run_noise --merge-only (no simulation: put the raw rows back into summary.csv)
"""
import os, sys
if not __package__:   # run as a file (e.g. VS Code Run button): make the project root importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time, argparse, os, shutil
from multiprocessing import Pool
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qaoa.core import (cost_vector, brute_force, run_qaoa, run_cobyla, Objective,
                  approx_ratio, optimality_gap)
from qaoa.instances import make_instance
from qaoa.qaoa_qiskit import NoisyQAOA

OUT = "results"
N_LIST = [8, 10]
P_LIST = [1, 2, 3]
P1, P2 = 0.001, 0.01
VARIANTS = [("noiseless", "noiseless"), ("noisy reuse", "noisy (reuse noiseless angles)"),
            ("noisy re-opt", "noisy (re-optimised under noise)")]


def task(args):
    n, inst, *rest = args
    reopt = rest[0] if rest else True
    pos, w = make_instance(n, inst)
    costs = cost_vector(w)
    W = w[np.triu_indices(n, 1)].sum()
    c_min, _ = brute_force(costs)
    opt_mask = costs <= c_min + 1e-9
    rng = np.random.default_rng(4242 * n + inst)
    rows = []

    def add(p, variant, F, probs, evals, runtime):
        rows.append(dict(N=n, inst=inst, p=p, variant=variant, F=F, gap=optimality_gap(F, W, c_min),
                         ratio=approx_ratio(F, W, c_min), p_opt=float(probs[opt_mask].sum()),
                         evals=evals, runtime=runtime))

    for p in P_LIST:
        r = run_qaoa(w, costs, p, "cobyla", rng, restarts=5, maxiter=100, c_min=c_min)
        x = r["params"]
        add(p, "noiseless", r["F"], _probs_ideal(costs, n, x, p), r["nfev"], r["runtime"])

        noisy = NoisyQAOA(w, p, P1, P2)
        t = time.perf_counter()
        pr = noisy.probs(x)
        add(p, "noisy reuse", float(pr @ costs), pr, 1, time.perf_counter() - t)
        if not reopt:
            continue

        def ev(z):
            q = noisy.probs(z)
            return float(q @ costs), q
        obj = Objective(costs, n, p, W, rng, evaluate=ev)
        t = time.perf_counter()
        x2 = run_cobyla(obj, x, maxiter=100)
        e2, pr2 = ev(x2)
        add(p, "noisy re-opt", e2, pr2, obj.nfev, time.perf_counter() - t)
    return rows


def _probs_ideal(costs, n, x, p):
    from qaoa.core import qaoa_expectation
    return qaoa_expectation(costs, n, x, p)[1]


# ----------------------------------------------------------------------------
STYLE = {"noiseless": ("#1d3fae", "-", "o"), "noisy reuse": ("#e76f51", "--", "s"),
         "noisy re-opt": ("#2a9d8f", ":", "^")}


def fig_noise(df, path, n_inst):
    fig, axs = plt.subplots(1, len(N_LIST), figsize=(10.5, 4.6), sharey=True)
    plans = df.groupby("variant").inst.nunique()
    for ax, n in zip(axs, N_LIST):
        for v, label in VARIANTS:
            if plans[v] < n_inst:        # never draw means over different sets of floor plans side by side
                continue
            col, ls, mk = STYLE[v]
            g = df[(df.N == n) & (df.variant == v)].groupby("p").gap.agg(["mean", "std"])
            ax.errorbar(g.index, g["mean"], g["std"], color=col, ls=ls, marker=mk, ms=6, lw=1.6,
                        capsize=2, label=label)
        ax.axhline(1.0, color="gray", ls="--", lw=1)
        ax.text(P_LIST[-1] + 0.05, 1.0, "random (G=1)", color="gray", fontsize=8, va="bottom", ha="right")
        ax.set_title(f"N={n}"); ax.set_xticks(P_LIST); ax.set_xlabel("QAOA depth p"); ax.grid(alpha=.3)
        ax.set_ylim(bottom=0)
    axs[0].set_ylabel("normalised optimality gap $G$ of $\\langle H_C\\rangle$")
    axs[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"Depolarizing noise (1q {P1:.1%}, 2q {P2:.0%}), mean ± std over {n_inst} floor plans, COBYLA",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def append_summary(df, path):
    summ = (df.groupby(["N", "p", "variant"])
              .agg(ratio_mean=("ratio", "mean"), ratio_std=("ratio", "std"),
                   gap_mean=("gap", "mean"), gap_std=("gap", "std"), p_opt=("p_opt", "mean"),
                   runtime_s=("runtime", "mean"), evals=("evals", "mean")).reset_index())
    plans = df.groupby("variant").inst.nunique()
    tag = {v: v if plans[v] == plans.max() else f"{v}, {plans[v]} plans" for v in plans.index}
    summ["method"] = [f"QAOA p={p} COBYLA <H> [{tag[v]}]" for p, v in zip(summ.p, summ.variant)]
    summ = summ.drop(columns=["p", "variant"])
    old = pd.read_csv(path)
    old = old[~old.method.str.contains(r"\[nois", regex=True)]      # idempotent
    out = pd.concat([old, summ[old.columns]], ignore_index=True)
    out.to_csv(path, index=False)
    return summ


def reuse_only(n_inst):
    raw = f"{OUT}/exp_d_noise_raw.csv"
    keep = f"{OUT}/exp_d_noise_raw_5plans.csv"
    old = pd.read_csv(raw)
    if not os.path.exists(keep):
        shutil.copy(raw, keep)
    t0 = time.perf_counter()
    print(f"Exp D (reuse only): N={N_LIST} x {n_inst} floor plans, p={P_LIST}", flush=True)
    with Pool(2) as pool:
        rows = sum(pool.map(task, [(n, i, False) for n in N_LIST for i in range(n_inst)], chunksize=1), [])
    new = pd.DataFrame(rows)
    # the floor plans already run must come out the same, or the kept re-opt rows would not be comparable
    key = ["N", "inst", "p", "variant"]
    m = new.merge(old, on=key, suffixes=("", "_old"))
    print(f"rows shared with the previous run: {len(m)}, max |gap difference|: {(m.gap - m.gap_old).abs().max():.2e}")
    df = pd.concat([new, old[old.variant == "noisy re-opt"]], ignore_index=True)
    df.to_csv(raw, index=False)
    fig_noise(df, f"{OUT}/fig5_noise.png", n_inst)
    append_summary(df, f"{OUT}/summary.csv")
    print(f"done in {time.perf_counter()-t0:.0f}s")
    print(new.groupby(["N", "p", "variant"]).gap.mean().unstack("variant").round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-inst", type=int, default=None)
    ap.add_argument("--reuse-only", action="store_true",
                    help="extend [noiseless] and [noisy reuse] to --n-inst plans (default 20); "
                         "the [noisy re-opt] rows already in exp_d_noise_raw.csv are kept as they are")
    ap.add_argument("--merge-only", action="store_true",
                    help="no simulation: re-append the rows of exp_d_noise_raw.csv to summary.csv "
                         "(needed after run_experiments.py regenerates summary.csv)")
    args = ap.parse_args()
    if args.merge_only:
        summ = append_summary(pd.read_csv(f"{OUT}/exp_d_noise_raw.csv"), f"{OUT}/summary.csv")
        print(f"merged {len(summ)} noise rows into {OUT}/summary.csv")
        return
    if args.reuse_only:
        reuse_only(args.n_inst or 20)
        return
    n_inst = args.n_inst or (2 if args.quick else 5)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.perf_counter()
    print(f"Exp D: N={N_LIST} x {n_inst} floor plans, p={P_LIST}, noise 1q={P1} 2q={P2}", flush=True)
    with Pool(2) as pool:
        rows = sum(pool.map(task, [(n, i) for n in N_LIST for i in range(n_inst)], chunksize=1), [])
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/exp_d_noise_raw.csv", index=False)
    fig_noise(df, f"{OUT}/fig5_noise.png", n_inst)
    summ = append_summary(df, f"{OUT}/summary.csv")
    print(f"done in {time.perf_counter()-t0:.0f}s")
    piv = df.groupby(["N", "p", "variant"]).gap.mean().unstack("variant")[[v for v, _ in VARIANTS]]
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
