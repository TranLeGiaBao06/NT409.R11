"""
Exp E: does a larger optimisation budget lower the p=3 gap?  (re-run of Exp A, p=3, COBYLA, exact)

  N in {10, 12}; COBYLA maxiter in {100, 300, 1000}; restarts in {5, 20}.
  Everything else as in Exp A: same floor plans (make_instance), rhobeg=0.5, x0 drawn as
  gamma ~ U(0,1), beta ~ U(0,pi/2), exact (noiseless) objective, gap G of <H_C> of the best restart.

For a paired comparison the 20 starting points of a floor plan are drawn once and reused for every
maxiter. "5 restarts" = the first 5 of those 20 starts, which is exactly what an independent
5-restart run with the same seed would do. Noise-free numpy simulator.

Writes results/exp_e_budget_raw.csv and results/exp_e_budget_table.{csv,md}.
Usage:  python -m experiments.run_budget [--n-inst 20] [--quick]

--depth-compare runs the same grid for p=1 and p=2 (results/exp_e2_depth_raw.csv) and compares them
with the p=3 rows of exp_e_budget_raw.csv at equal budget (results/exp_e2_depth_table.{csv,md}).
Unlike the budget comparison, p=3 vs p=1,2 is not nested by construction, so win/loss counts are
informative here.
"""
import os, sys
if not __package__:   # run as a file (e.g. VS Code Run button): make the project root importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time, argparse, os
from multiprocessing import Pool
import numpy as np
import pandas as pd

from qaoa.core import (cost_vector, brute_force, Objective, run_cobyla, qaoa_expectation,
                  optimality_gap)
from qaoa.instances import make_instance

OUT = "results"
N_LIST = [10, 12]
P = 3
MAXITERS = [100, 300, 1000]
RESTARTS = [5, 20]


def task(args):
    n, inst, *rest = args
    p = rest[0] if rest else P
    pos, w = make_instance(n, inst)
    costs = cost_vector(w)
    W = w[np.triu_indices(n, 1)].sum()
    c_min, opt = brute_force(costs)
    rng = np.random.default_rng(31000 * n + inst)
    x0s = [np.concatenate([rng.uniform(0, 1.0, p), rng.uniform(0, np.pi / 2, p)])
           for _ in range(max(RESTARTS))]
    rows = []
    for maxiter in MAXITERS:
        F, nfev, popt = [], [], []
        t0 = time.perf_counter()
        for x0 in x0s:
            obj = Objective(costs, n, p, W, rng, shots=None)
            x = run_cobyla(obj, x0, maxiter=maxiter)
            e, probs = qaoa_expectation(costs, n, x, p)
            F.append(e); nfev.append(obj.nfev); popt.append(float(probs[costs <= c_min + 1e-9].sum()))
        runtime = time.perf_counter() - t0
        for k in RESTARTS:
            j = int(np.argmin(F[:k]))
            rows.append(dict(N=n, inst=inst, p=p, maxiter=maxiter, restarts=k, F=F[j],
                             gap=optimality_gap(F[j], W, c_min), p_opt=popt[j],
                             mean_restart_gap=float(np.mean([optimality_gap(f, W, c_min) for f in F[:k]])),
                             nfev_total=int(sum(nfev[:k])), nfev_mean=float(np.mean(nfev[:k])),
                             hit_maxiter=float(np.mean([m >= maxiter for m in nfev[:k]])),
                             runtime=runtime * k / max(RESTARTS)))
    return rows


def build_table(df):
    base = df[(df.maxiter == 100) & (df.restarts == 5)].set_index(["N", "inst"]).gap
    recs = []
    for (n, m, k), g in df.groupby(["N", "maxiter", "restarts"]):
        d = g.set_index("inst").gap - base.loc[n].reindex(g.set_index("inst").index)
        recs.append(dict(
            N=n, maxiter=m, restarts=k,
            gap_mean=g.gap.mean(), gap_std=g.gap.std(),
            d_vs_base_mean=d.mean(), d_vs_base_sem=d.std() / np.sqrt(len(d)),
            plans_improved=int((d < -1e-9).sum()), plans_worse=int((d > 1e-9).sum()), n_plans=len(d),
            p_opt=g.p_opt.mean(), nfev_per_restart=g.nfev_mean.mean(),
            pct_restarts_hit_maxiter=100 * g.hit_maxiter.mean(), evals_total=g.nfev_total.mean()))
    return pd.DataFrame(recs).sort_values(["N", "restarts", "maxiter"]).reset_index(drop=True)


def to_markdown(t):
    lines = []
    for n in sorted(t.N.unique()):
        lines += [f"**N={n}, p=3, COBYLA** (mean ± std of G over {int(t[t.N==n].n_plans.iloc[0])} floor plans; "
                  "Δ = paired change vs maxiter=100, restarts=5, ± s.e.m.)", "",
                  "| restarts | maxiter | gap G | Δ vs base | plans better / worse | P(optimum) | evals/restart | restarts hitting maxiter | total evals |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in t[t.N == n].itertuples():
            lines.append(f"| {r.restarts} | {r.maxiter} | {r.gap_mean:.3f} ± {r.gap_std:.3f} | "
                         f"{r.d_vs_base_mean:+.3f} ± {r.d_vs_base_sem:.3f} | {r.plans_improved} / {r.plans_worse} | "
                         f"{100*r.p_opt:.2f}% | {r.nfev_per_restart:.0f} | {r.pct_restarts_hit_maxiter:.0f}% | "
                         f"{r.evals_total:.0f} |")
        lines.append("")
    return "\n".join(lines)


def depth_table(df):
    """Compare p=1,2,3 at equal budget. Paired per floor plan; delta < 0 means p=3 has the lower gap."""
    from scipy.stats import wilcoxon
    recs = []
    for (n, m, k), g in df.groupby(["N", "maxiter", "restarts"]):
        gap = g.pivot(index="inst", columns="p", values="gap")
        popt = g.pivot(index="inst", columns="p", values="p_opt")
        rec = dict(N=n, maxiter=m, restarts=k, n_plans=len(gap))
        for p in (1, 2, 3):
            rec[f"gap_p{p}"], rec[f"gap_std_p{p}"], rec[f"p_opt_p{p}"] = gap[p].mean(), gap[p].std(), popt[p].mean()
        for q in (1, 2):
            d = gap[3] - gap[q]
            rec[f"d_p3_vs_p{q}"], rec[f"d_sem_p{q}"] = d.mean(), d.sem()
            rec[f"p3_better_than_p{q}"], rec[f"p3_worse_than_p{q}"] = int((d < -1e-9).sum()), int((d > 1e-9).sum())
            rec[f"wilcoxon_p_vs_p{q}"] = float(wilcoxon(d).pvalue) if (d != 0).any() else 1.0
        recs.append(rec)
    return pd.DataFrame(recs).sort_values(["N", "restarts", "maxiter"]).reset_index(drop=True)


def depth_markdown(t):
    lines = ["Gap G of <H_C>, COBYLA, exact objective, best restart. d = paired change p=3 minus p=q, mean ± s.e.m.; "
             "better/worse = floor plans where p=3 is better/worse than p=q; W = Wilcoxon signed-rank p-value.", "",
             "| N | restarts | maxiter | G p=1 | G p=2 | G p=3 | d vs p=1 | better/worse | W | d vs p=2 | better/worse | W | P(opt) p=1 | p=2 | p=3 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        lines.append(
            f"| {r.N} | {r.restarts} | {r.maxiter} | {r.gap_p1:.3f} | {r.gap_p2:.3f} | {r.gap_p3:.3f} | "
            f"{r.d_p3_vs_p1:+.3f} ± {r.d_sem_p1:.3f} | {r.p3_better_than_p1}/{r.p3_worse_than_p1} | {r.wilcoxon_p_vs_p1:.3g} | "
            f"{r.d_p3_vs_p2:+.3f} ± {r.d_sem_p2:.3f} | {r.p3_better_than_p2}/{r.p3_worse_than_p2} | {r.wilcoxon_p_vs_p2:.3g} | "
            f"{100*r.p_opt_p1:.2f}% | {100*r.p_opt_p2:.2f}% | {100*r.p_opt_p3:.2f}% |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-inst", type=int, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--depth-compare", action="store_true", help="run p=1,2 and compare with the p=3 rows")
    args = ap.parse_args()
    n_inst = args.n_inst or (2 if args.quick else 20)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.perf_counter()
    if args.depth_compare:
        print(f"Exp E2: N={N_LIST} x {n_inst} floor plans, p=1,2, maxiter={MAXITERS}, restarts={RESTARTS}", flush=True)
        with Pool(2) as pool:
            rows = sum(pool.map(task, [(n, i, p) for p in (1, 2) for n in N_LIST for i in range(n_inst)], chunksize=1), [])
        low = pd.DataFrame(rows)
        low.to_csv(f"{OUT}/exp_e2_depth_raw.csv", index=False)
        p3 = pd.read_csv(f"{OUT}/exp_e_budget_raw.csv")
        p3["p"] = P
        p3 = p3[p3.inst < n_inst]
        t = depth_table(pd.concat([low, p3], ignore_index=True))
        t.to_csv(f"{OUT}/exp_e2_depth_table.csv", index=False)
        md = depth_markdown(t)
        open(f"{OUT}/exp_e2_depth_table.md", "w", encoding="utf-8").write(md)
        print(f"done in {time.perf_counter()-t0:.0f}s\n")
        print(md)
        return
    print(f"Exp E: N={N_LIST} x {n_inst} floor plans, p={P}, maxiter={MAXITERS}, restarts={RESTARTS}", flush=True)
    with Pool(2) as pool:
        rows = sum(pool.map(task, [(n, i) for n in N_LIST for i in range(n_inst)], chunksize=1), [])
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/exp_e_budget_raw.csv", index=False)
    t = build_table(df)
    t.to_csv(f"{OUT}/exp_e_budget_table.csv", index=False)
    md = to_markdown(t)
    open(f"{OUT}/exp_e_budget_table.md", "w", encoding="utf-8").write(md)
    print(f"done in {time.perf_counter()-t0:.0f}s\n")
    print(md)


if __name__ == "__main__":
    main()
