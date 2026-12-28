"""
Reproducible source for every number the README / report quotes that is not in the Exp A-F tables.
Writes results/checks.json.

  qiskit_vs_numpy      <H_C> and full distribution, Qiskit Statevector vs core.py (as in the test)
  backend_divergence   SPSA end point, numpy vs qiskit vs numpy + 1e-14 jitter (N=8, p=2, 30 plans)
  optimizer_returned   N=10, p=2, 10 plans x 5 restarts, same seeds/budget as Exp B: gap at the point
                       the optimiser RETURNS, per restart and best of 5, COBYLA vs SPSA, paired test
  backend_speed        seconds per evaluation, numpy vs qiskit
  exp_d_derived        paired differences and spreads computed from results/exp_d_noise_raw.csv
  exp_e2_p2_vs_p1      p=2 vs p=1 at equal budget, from results/exp_e2_depth_raw.csv
  seed_sensitivity     same plans and protocol, different starting points: Exp A vs Exp D vs Exp E/E2
  exp_a_optimizers     COBYLA vs SPSA gap of <H_C> from results/summary.csv
  exp_a_main           main table, P(optimum)/uniform, ratio and runtime ranges from results/summary.csv
  exp_f_derived        counts and ranges from the results/exp_f_sensitivity_*.csv tables

Usage: python -m experiments.run_checks     (run on an otherwise idle machine: it measures time)
       python -m experiments.run_checks exp_d_derived exp_e2_p2_vs_p1    (recompute only these, keep the rest)
"""
import os, sys
if not __package__:   # run as a file (e.g. VS Code Run button): make the project root importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json, sys, time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from qaoa.core import (make_floorplan, interference_graph, graph_to_weights, cost_vector, brute_force, qaoa_expectation,
                  make_evaluator, Objective, run_cobyla, run_spsa, optimality_gap)
from qaoa.qaoa_qiskit import QiskitQAOA
from qaoa.instances import make_instance

OUT = "results/checks.json"


def setup(n, inst):
    _, w = make_instance(n, inst)
    costs = cost_vector(w)
    return w, costs, w[np.triu_indices(n, 1)].sum(), brute_force(costs)[0]


def draw_x0(rng, p):
    return np.concatenate([rng.uniform(0, 1.0, p), rng.uniform(0, np.pi / 2, p)])


def qiskit_vs_numpy():
    worst_e, worst_p = 0.0, 0.0
    for seed, n in enumerate([4, 5, 6, 7, 8]):
        rng = np.random.default_rng(100 + seed)
        w = graph_to_weights(interference_graph(make_floorplan(n, rng), alpha=3.0))
        costs = cost_vector(w)
        for p in (1, 2, 3):
            q = QiskitQAOA(w, p)
            for _ in range(3):
                x = draw_x0(rng, p)
                e, pr = qaoa_expectation(costs, n, x, p)
                worst_e = max(worst_e, abs(e - q.expectation(x)))
                worst_p = max(worst_p, float(np.abs(pr - q.probs(x)).max()))
    return dict(n_plans=5, N=[4, 5, 6, 7, 8], p=[1, 2, 3], parameter_sets_per_case=3,
                max_abs_diff_expectation=worst_e, max_abs_diff_probability=worst_p)


def backend_divergence(n=8, p=2, plans=30, threshold=1e-4):
    def end_energy(ev, costs, W, inst):
        rng = np.random.default_rng(inst)
        x0 = draw_x0(rng, p)
        return ev(run_spsa(Objective(costs, n, p, W, rng, evaluate=ev), x0, rng, maxiter=100))[0]

    diverged = dict(qiskit=0, numpy_plus_1e14_jitter=0)
    for inst in range(plans):
        w, costs, W, _ = setup(n, inst)
        base = make_evaluator(w, costs, p, "numpy")

        def jitter(x):
            e, pr = base(x)
            return e * (1 + 1e-14 * np.sin(1e6 * x.sum())), pr
        ref = end_energy(base, costs, W, inst)
        diverged["qiskit"] += abs(end_energy(make_evaluator(w, costs, p, "qiskit"), costs, W, inst) - ref) > threshold
        diverged["numpy_plus_1e14_jitter"] += abs(end_energy(jitter, costs, W, inst) - ref) > threshold
    return dict(N=n, p=p, optimizer="spsa", plans=plans, threshold_on_final_energy=threshold,
                runs_diverged={k: int(v) for k, v in diverged.items()})


def optimizer_returned(n=10, p=2, plans=10, restarts=5):
    rows = []
    for inst in range(plans):
        w, costs, W, c_min = setup(n, inst)
        for opt in ("cobyla", "spsa"):
            for shots in (None, 1024):
                rng = np.random.default_rng(555 + inst)              # same seeding as exp_b_task
                for r in range(restarts):
                    x0 = draw_x0(rng, p)
                    obj = Objective(costs, n, p, W, rng, shots=shots)
                    x = run_cobyla(obj, x0, maxiter=200) if opt == "cobyla" else run_spsa(obj, x0, rng, maxiter=100)
                    tr = np.array(obj.trace)[:, 1] * W
                    rows.append(dict(inst=inst, optimizer=opt, shots=shots or 0, restart=r,
                                     returned=optimality_gap(qaoa_expectation(costs, n, x, p)[0], W, c_min),
                                     best_evaluated=optimality_gap(tr.min(), W, c_min), nfev=obj.nfev))
    df = pd.DataFrame(rows)
    out = dict(N=n, p=p, plans=plans, restarts=restarts, by_objective={})
    for shots, g in df.groupby("shots"):
        summ = {}
        per_plan = {}
        for opt, h in g.groupby("optimizer"):
            mean_plan = h.groupby("inst").returned.mean()
            best_plan = h.groupby("inst").returned.min()      # selecting the best restart uses the exact energy
            per_plan[opt] = (mean_plan, best_plan)
            summ[opt] = dict(returned_mean_all_restarts=float(h.returned.mean()),
                             returned_best_of_5=float(best_plan.mean()),
                             best_evaluated_mean_all_restarts=float(h.best_evaluated.mean()),
                             restarts_with_returned_gap_above_0p9=int((h.returned > 0.9).sum()),
                             restarts_total=len(h), mean_nfev=float(h.nfev.mean()))
        for label, i in (("mean_all_restarts", 0), ("best_of_5", 1)):
            d = per_plan["cobyla"][i] - per_plan["spsa"][i]
            summ[f"paired_cobyla_minus_spsa_{label}"] = dict(
                mean=float(d.mean()), sem=float(d.sem()), plans_cobyla_better=int((d < 0).sum()),
                plans_spsa_better=int((d > 0).sum()), wilcoxon_p=float(wilcoxon(d).pvalue))
        out["by_objective"]["1024_shots" if shots else "exact"] = summ
    return out


def backend_speed(repeats=30):
    out = []
    for n in (8, 10, 12):
        w, costs, _, _ = setup(n, 0)
        for p in (1, 3):
            x = np.concatenate([np.full(p, 0.5), np.full(p, 0.4)])
            sec = {}
            for be in ("numpy", "qiskit"):
                ev = make_evaluator(w, costs, p, be)
                ts = []
                for _ in range(repeats):
                    t = time.perf_counter(); ev(x); ts.append(time.perf_counter() - t)
                sec[be] = float(np.median(ts))
            out.append(dict(N=n, p=p, numpy_s=sec["numpy"], qiskit_s=sec["qiskit"], ratio=sec["qiskit"] / sec["numpy"]))
    return out


def exp_d_derived():
    """Every comparison is paired on floor plans that have both variants (re-opt only has the first 5)."""
    d = pd.read_csv("results/exp_d_noise_raw.csv")
    gap = d.pivot_table(index=["N", "inst", "p"], columns="variant", values="gap")
    popt = d.pivot_table(index=["N", "inst", "p"], columns="variant", values="p_opt")
    rows, trend = [], []
    for (n, p), g in gap.groupby(level=["N", "p"]):
        inc = g["noisy reuse"] - g["noiseless"]
        po = popt.loc[g.index]
        common = g.dropna(subset=["noisy re-opt"])
        gain = common["noisy reuse"] - common["noisy re-opt"]
        rows.append(dict(N=int(n), p=int(p), plans=len(g),
                         noiseless=g["noiseless"].mean(), noiseless_std=g["noiseless"].std(),
                         noisy_reuse=g["noisy reuse"].mean(), noisy_reuse_std=g["noisy reuse"].std(),
                         p_opt_noiseless=po["noiseless"].mean(), p_opt_noisy_reuse=po["noisy reuse"].mean(),
                         increase_from_noise=inc.mean(), increase_sem=inc.sem(),
                         plans_worse_under_noise=int((inc > 0).sum()), wilcoxon_p=float(wilcoxon(inc).pvalue),
                         reopt_plans=len(common), reuse_on_reopt_plans=common["noisy reuse"].mean(),
                         noisy_reopt=common["noisy re-opt"].mean(), reopt_gain=gain.mean()))
    for n, g in gap.groupby(level="N"):
        inc = (g["noisy reuse"] - g["noiseless"]).unstack("p")
        noisy = g["noisy reuse"].unstack("p")
        ideal = g["noiseless"].unstack("p")
        pair = lambda x: dict(mean=float(x.mean()), sem=float(x.sem()), plans_positive=int((x > 0).sum()),
                              plans=len(x), wilcoxon_p=float(wilcoxon(x).pvalue))
        trend.append(dict(N=int(n), increase_p3_minus_p1=pair(inc[3] - inc[1]), increase_p2_minus_p1=pair(inc[2] - inc[1]),
                          noisy_gap_p3_minus_p1=pair(noisy[3] - noisy[1]), noiseless_gap_p3_minus_p1=pair(ideal[3] - ideal[1])))
    s = d[d.variant != "noisy re-opt"].groupby(["N", "p", "variant"]).gap.std()
    return dict(plans_per_N=int(d[d.variant == "noisy reuse"].groupby("N").inst.nunique().iloc[0]),
                reopt_plans_per_N=int(d[d.variant == "noisy re-opt"].groupby("N").inst.nunique().iloc[0]),
                rows=rows, trend_with_depth=trend, gap_std_min=float(s.min()), gap_std_max=float(s.max()),
                max_reopt_gain=max(r["reopt_gain"] for r in rows))


def seed_sensitivity():
    """Same floor plans (inst 0-19) and same protocol (COBYLA, 5 restarts, 100 iterations, exact objective), but
    different random starting points: Exp A vs the noiseless rows of Exp D vs Exp E/E2."""
    a = pd.read_csv("results/summary.csv")
    d = pd.read_csv("results/exp_d_noise_raw.csv")
    d = d[d.variant == "noiseless"].groupby(["N", "p"]).gap.mean()
    e = pd.concat([pd.read_csv("results/exp_e_budget_raw.csv").assign(p=3), pd.read_csv("results/exp_e2_depth_raw.csv")])
    e = e[(e.maxiter == 100) & (e.restarts == 5)].groupby(["N", "p"]).gap.mean()
    rows = []
    for n in (8, 10, 12):
        for p in (1, 2, 3):
            vals = dict(exp_a=float(a[(a.N == n) & (a.method == f"QAOA p={p} COBYLA <H>")].gap_mean.iloc[0]))
            if (n, p) in d.index:
                vals["exp_d_noiseless"] = float(d.loc[(n, p)])
            if (n, p) in e.index:
                vals["exp_e"] = float(e.loc[(n, p)])
            rows.append(dict(N=n, p=p, **vals, spread=max(vals.values()) - min(vals.values())))
    return dict(rows=rows, max_spread=max(r["spread"] for r in rows))


def exp_e2_p2_vs_p1():
    """p=2 minus p=1 at equal budget (exp_e2_depth_table only compares p=3 with p=1 and p=2)."""
    d = pd.read_csv("results/exp_e2_depth_raw.csv")
    rows = []
    for (n, m, k), g in d.groupby(["N", "maxiter", "restarts"]):
        gap = g.pivot(index="inst", columns="p", values="gap")
        x = gap[2] - gap[1]
        rows.append(dict(N=int(n), maxiter=int(m), restarts=int(k), gap_p1=gap[1].mean(), gap_p2=gap[2].mean(),
                         d_p2_minus_p1=x.mean(), sem=x.sem(), plans_p2_better=int((x < -1e-9).sum()),
                         plans_p2_worse=int((x > 1e-9).sum()), wilcoxon_p=float(wilcoxon(x).pvalue)))
    return rows


def exp_a_optimizers():
    s = pd.read_csv("results/summary.csv")
    rows = []
    for n in sorted(s.N.unique()):
        for p in (1, 2, 3):
            g = {o: s[(s.N == n) & (s.method == f"QAOA p={p} {o} <H>")].gap_mean.iloc[0] for o in ("COBYLA", "SPSA")}
            rows.append(dict(N=int(n), p=p, cobyla=float(g["COBYLA"]), spsa=float(g["SPSA"])))
    return dict(rows=rows, cases=len(rows), cases_cobyla_lower=sum(r["cobyla"] < r["spsa"] for r in rows))


def exp_a_main():
    s = pd.read_csv("results/summary.csv")
    q = s[s.method.str.fullmatch(r"QAOA p=\d COBYLA <H>")].copy()
    q["p"] = q.method.str[7].astype(int)
    q["p_opt_over_uniform"] = q.p_opt / (2.0 / 2.0 ** q.N)
    span = lambda v: [float(v.min()), float(v.max())]
    ratio = lambda m: span(s[s.method == m].ratio_mean)
    rt = lambda m: span(s[s.method == m].runtime_s)
    return dict(
        table=q[["N", "p", "gap_mean", "gap_std", "p_opt", "p_opt_over_uniform", "runtime_s"]].to_dict("records"),
        p_opt_over_uniform_range=span(q.p_opt_over_uniform),
        ratio_range={m: ratio(m) for m in ("Greedy", "Simulated Annealing", "QAOA p=3 COBYLA best-sample")},
        gap_range={m: span(s[s.method == m].gap_mean) for m in ("Greedy", "Simulated Annealing")},
        runtime_range_s={m: rt(m) for m in ("Greedy", "Simulated Annealing", "QAOA p=1 COBYLA <H>", "QAOA p=3 COBYLA <H>")})


def exp_f_derived():
    pe = pd.read_csv("results/exp_f_sensitivity_depth.csv")
    wl = pd.read_csv("results/exp_f_sensitivity_winloss.csv")
    vs = pd.read_csv("results/exp_f_sensitivity_vs_classical.csv")
    clear = pe[(pe.d_p1_to_p3 < 0) & (pe.d_p1_to_p3.abs() > 2 * pe.d_sem)]
    gaps = vs[vs.method.isin(["Greedy", "SA", "QAOA p=1 <H>", "QAOA p=2 <H>", "QAOA p=3 <H>"])].groupby("method").gap
    return dict(
        cells=len(pe), cells_p3_lower_than_p1=int((pe.d_p1_to_p3 < 0).sum()),
        cells_p3_lower_by_more_than_2sem=len(clear), clear_cells_by_N={int(k): int(v) for k, v in clear.N.value_counts().items()},
        cells_p3_higher=pe[pe.d_p1_to_p3 > 0][["alpha", "shadow", "N", "d_p1_to_p3", "d_sem"]].to_dict("records"),
        mean_gap_p3_by_alpha_shadow=pe.groupby(["alpha", "shadow"]).gap_p3.mean().round(4).reset_index().to_dict("records"),
        win_loss_qaoa_p3_expectation={b: g[["qaoa_better", "tie", "qaoa_worse"]].sum().astype(int).to_dict() for b, g in wl.groupby("baseline")},
        gap_range={m: [float(g.min()), float(g.max())] for m, g in gaps})


def main():
    # names on the command line = recompute only those and keep the rest of checks.json
    only = set(sys.argv[1:])
    res = json.load(open(OUT)) if only else {}
    for name, fn in [("exp_a_main", exp_a_main), ("exp_f_derived", exp_f_derived),
                     ("exp_d_derived", exp_d_derived), ("exp_e2_p2_vs_p1", exp_e2_p2_vs_p1),
                     ("seed_sensitivity", seed_sensitivity),
                     ("exp_a_optimizers", exp_a_optimizers),
                     ("qiskit_vs_numpy", qiskit_vs_numpy), ("optimizer_returned", optimizer_returned),
                     ("backend_divergence", backend_divergence), ("backend_speed", backend_speed)]:
        if only and name not in only:
            continue
        t = time.perf_counter()
        res[name] = fn()
        print(f"{name}: {time.perf_counter()-t:.0f}s", flush=True)
        json.dump(res, open(OUT, "w"), indent=1)       # keep partial results if a later check fails
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
