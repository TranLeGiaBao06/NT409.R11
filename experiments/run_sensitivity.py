"""
Exp F: are the Exp A conclusions robust to the path-loss exponent and to shadowing?

  alpha in {2.5, 3.0, 3.7}  x  shadowing sigma in {0, 4} dB   (6 configurations)
  N in {6, 8, 10, 12}, p in {1, 2, 3}, COBYLA (5 restarts, 100 iterations), exact objective,
  Random / Greedy / Simulated Annealing baselines - the same protocol and the same floor-plan
  positions as Exp A (make_instance seeds); only the weights w_ij change. With shadowing the extra
  log-normal draws come from the same per-instance rng after the positions.

Questions answered by the tables:
  1. QAOA vs Greedy / SA, on the main metrics of the report: gap G of <H_C> and P(measure optimum)
     for QAOA, against gap G and % of plans solved exactly for Greedy / SA, plus per-floor-plan
     win/tie/loss of QAOA p=3 <H_C> against each baseline's cost.
     Best-of-2048 rows are kept only as a control: per README note 1 this metric cannot separate
     the algorithms at N <= 12 (Random best-of-2048 also reaches about 1).
  2. Effect of depth p: gap G of <H_C> at p=1,2,3 and the paired change p=1 -> 3.

Writes results/exp_f_sensitivity_raw.csv, exp_f_sensitivity_*.csv/.md, fig6_sensitivity.png
Usage:  python -m experiments.run_sensitivity [--n-inst 20] [--quick]
"""
import os, sys
if not __package__:   # run as a file (e.g. VS Code Run button): make the project root importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time, argparse, os
from multiprocessing import Pool
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qaoa.core import (make_floorplan, interference_graph, graph_to_weights, cost_vector, brute_force, random_sampling,
                  greedy, simulated_annealing, run_qaoa, approx_ratio, optimality_gap)

OUT = "results"
N_LIST = [6, 8, 10, 12]
P_LIST = [1, 2, 3]
ALPHAS = [2.5, 3.0, 3.7]
SHADOWS = [0.0, 4.0]
SHOTS_FINAL = 2048
OPT_TOL = 1e-9


def task(args):
    alpha, shadow, n, inst = args
    rng = np.random.default_rng(1000 * n + inst)                 # same seed/positions as Exp A
    pos = make_floorplan(n, rng)
    w = graph_to_weights(interference_graph(pos, alpha=alpha, shadow_sigma_db=shadow, rng=rng))
    rng = np.random.default_rng(777 * n + inst)
    costs = cost_vector(w)
    W = w[np.triu_indices(n, 1)].sum()
    c_min, _ = brute_force(costs)
    rows = []

    def add(method, cost, p=0, **kw):
        rows.append(dict(alpha=alpha, shadow=shadow, N=n, inst=inst, method=method, p=p, cost=cost,
                         gap=optimality_gap(cost, W, c_min), ratio=approx_ratio(cost, W, c_min),
                         optimal=bool(cost <= c_min + OPT_TOL), **kw))

    t = time.perf_counter(); rb, _, _ = random_sampling(w, rng, k=SHOTS_FINAL)
    add("Random best-of-2048", rb, runtime=time.perf_counter() - t)
    t = time.perf_counter(); gc, _ = greedy(w)
    add("Greedy", gc, runtime=time.perf_counter() - t)
    t = time.perf_counter(); sc, _ = simulated_annealing(w, rng, steps=2000)
    add("SA", sc, runtime=time.perf_counter() - t)
    for p in P_LIST:
        r = run_qaoa(w, costs, p, "cobyla", rng, restarts=5, maxiter=100, shots_final=SHOTS_FINAL,
                     c_min=c_min)
        add("QAOA <H>", r["F"], p=p, runtime=r["runtime"], p_opt=r["p_opt"])
        add("QAOA best-of-2048", r["best_sample_cost"], p=p, runtime=r["runtime"], p_opt=r["p_opt"])
    return rows


def tables(df):
    key = ["alpha", "shadow", "N"]
    # --- 1. QAOA vs classical -------------------------------------------------
    cl = (df[df.method.isin(["Greedy", "SA", "Random best-of-2048"])]
          .groupby(key + ["method"]).agg(gap=("gap", "mean"), ratio=("ratio", "mean"),
                                         pct_optimal=("optimal", "mean")).reset_index())
    # main metrics: gap of <H_C> and P(optimum) at every depth
    qh = (df[df.method == "QAOA <H>"].groupby(key + ["p"])
          .agg(gap=("gap", "mean"), ratio=("ratio", "mean"), p_opt=("p_opt", "mean")).reset_index())
    qh["method"] = [f"QAOA p={p} <H>" for p in qh.p]
    # control only (README note 1): best-of-2048 does not separate the algorithms at N <= 12
    q = df[(df.method == "QAOA best-of-2048") & (df.p == 3)]
    qa = q.groupby(key).agg(gap=("gap", "mean"), ratio=("ratio", "mean"),
                            pct_optimal=("optimal", "mean")).reset_index().assign(method="QAOA p=3 best-of-2048")
    vs = pd.concat([cl, qh.drop(columns="p"), qa]).sort_values(key + ["method"])
    vs["pct_optimal"] *= 100
    # win/tie/loss of QAOA p=3 <H_C> vs Greedy and vs SA (per floor plan, lower cost wins)
    wl = []
    for k, g in df.groupby(key):
        qc = g[(g.method == "QAOA <H>") & (g.p == 3)].set_index("inst").cost
        for b in ("Greedy", "SA"):
            bc = g[g.method == b].set_index("inst").cost.reindex(qc.index)
            wl.append(dict(zip(key, k), baseline=b, qaoa_better=int((qc < bc - OPT_TOL).sum()),
                           tie=int((abs(qc - bc) <= OPT_TOL).sum()), qaoa_worse=int((qc > bc + OPT_TOL).sum())))
    wl = pd.DataFrame(wl)
    # --- 2. effect of p ---------------------------------------------------------
    h = df[df.method == "QAOA <H>"]
    pg = h.groupby(key + ["p"]).gap.mean().unstack("p")
    pg.columns = [f"gap_p{c}" for c in pg.columns]
    piv = h.pivot_table(index=key + ["inst"], columns="p", values="gap")
    d = (piv[3] - piv[1]).groupby(level=key).agg(["mean", "sem"]).rename(
        columns={"mean": "d_p1_to_p3", "sem": "d_sem"})
    d["plans_p3_better"] = (piv[3] < piv[1] - 1e-9).groupby(level=key).sum()
    d["monotone_plans"] = ((piv[1] >= piv[2] - 1e-9) & (piv[2] >= piv[3] - 1e-9)).groupby(level=key).sum()
    pe = pg.join(d).reset_index()
    return vs.reset_index(drop=True), wl, pe


def fig_p(df, path):
    h = df[df.method == "QAOA <H>"]
    cols = {2.5: "#e76f51", 3.0: "#1d3fae", 3.7: "#2a9d8f"}
    mk = {2.5: "s", 3.0: "o", 3.7: "^"}
    fig, axs = plt.subplots(len(SHADOWS), len(N_LIST), figsize=(13, 6), sharey=True, sharex=True)
    for i, sh in enumerate(SHADOWS):
        for j, n in enumerate(N_LIST):
            ax = axs[i, j]
            for a in ALPHAS:
                g = h[(h.shadow == sh) & (h.N == n) & (h.alpha == a)].groupby("p").gap.agg(["mean", "sem"])
                ax.errorbar(g.index, g["mean"], g["sem"], color=cols[a], marker=mk[a], ms=5, lw=1.4,
                            capsize=2, label=f"α={a}")
            ax.set_title(f"N={n}, shadowing {sh:g} dB", fontsize=9)
            ax.set_xticks(P_LIST); ax.grid(alpha=.3)
            if i == len(SHADOWS) - 1: ax.set_xlabel("QAOA depth p")
            if j == 0: ax.set_ylabel("gap $G$ of $\\langle H_C\\rangle$")
    axs[0, 0].legend(fontsize=8)
    fig.suptitle("Effect of depth p under different path-loss exponent / shadowing (mean ± s.e.m., COBYLA)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-inst", type=int, default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n_inst = args.n_inst or (3 if args.quick else 20)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.perf_counter()
    tasks = [(a, s, n, i) for a in ALPHAS for s in SHADOWS for n in N_LIST for i in range(n_inst)]
    print(f"Exp F: {len(ALPHAS)*len(SHADOWS)} configs x {len(N_LIST)} sizes x {n_inst} plans = {len(tasks)} tasks", flush=True)
    with Pool(2) as pool:
        rows = sum(pool.map(task, tasks, chunksize=1), [])
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/exp_f_sensitivity_raw.csv", index=False)
    vs, wl, pe = tables(df)
    vs.to_csv(f"{OUT}/exp_f_sensitivity_vs_classical.csv", index=False)
    wl.to_csv(f"{OUT}/exp_f_sensitivity_winloss.csv", index=False)
    pe.to_csv(f"{OUT}/exp_f_sensitivity_depth.csv", index=False)
    fig_p(df, f"{OUT}/fig6_sensitivity.png")
    print(f"done in {time.perf_counter()-t0:.0f}s")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 500):
        print("\n== depth effect ==\n", pe.round(3).to_string(index=False))
        print("\n== gap G: QAOA <H_C> vs baselines (best-of-2048 rows are a control, README note 1) ==")
        print(vs.pivot_table(index=["alpha", "shadow", "N"], columns="method", values="gap").round(3).to_string())
        print("\n== P(measure optimum), QAOA <H_C> ==")
        print(vs.pivot_table(index=["alpha", "shadow", "N"], columns="method", values="p_opt").round(4).to_string())
        print("\n== % plans solved exactly, baselines (and best-of-2048 control) ==")
        print(vs.pivot_table(index=["alpha", "shadow", "N"], columns="method", values="pct_optimal").round(1).to_string())
        print("\n== win/tie/loss of QAOA p=3 <H_C> ==\n", wl.to_string(index=False))


if __name__ == "__main__":
    main()
