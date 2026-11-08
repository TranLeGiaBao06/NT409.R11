"""
Run all experiments for the project and write figures + tables to ./results.

  Exp A  quality vs number of APs      N in {6,8,10,12}, p in {1,2,3}, COBYLA and SPSA (exact)
  Exp B  convergence COBYLA vs SPSA    N=10, p=2, exact and finite-shot (1024) objective
  Exp C  one illustrative floor plan   N=10 : AP layout, interference graph, 2-channel split

Usage:  python run_experiments.py            (full:  20 instances per N)
        python run_experiments.py --quick    (smoke test: 3 instances per N)
"""
import sys, json, time, argparse
from multiprocessing import Pool
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from core import *

OUT = "results"
N_LIST = [6, 8, 10, 12]
P_LIST = [1, 2, 3]
SHOTS_FINAL = 2048
ALPHA = 3.0            # indoor path-loss exponent (assumption, state it in the report)
SHADOW_DB = 0.0        # log-normal shadowing sigma (dB); 0 = off
BACKEND = "numpy"      # QAOA simulator: "numpy" (core.py) or "qiskit" (qaoa_qiskit.py); set by --backend


def _set_backend(name):
    """Pool initializer: worker processes (spawn on Windows) do not inherit module globals."""
    global BACKEND
    BACKEND = name


def make_instance(n, inst):
    rng = np.random.default_rng(1000 * n + inst)
    pos = make_floorplan(n, rng)
    w = interference_weights(pos, alpha=ALPHA, shadow_sigma_db=SHADOW_DB, rng=rng)
    return pos, w


# ----------------------------------------------------------------------------
# Exp A
# ----------------------------------------------------------------------------
def exp_a_task(args):
    n, inst = args
    pos, w = make_instance(n, inst)
    rng = np.random.default_rng(777 * n + inst)
    costs = cost_vector(w)
    W = w[np.triu_indices(n, 1)].sum()
    c_min, opt = brute_force(costs)
    rows = []

    def add(method, cost, **kw):
        rows.append(dict(N=n, inst=inst, method=method, cost=cost,
                         ratio=approx_ratio(cost, W, c_min), gap=optimality_gap(cost, W, c_min),
                         norm_cost=cost / W, **kw))

    # classical baselines
    t = time.perf_counter(); rb, rm, _ = random_sampling(w, rng, k=SHOTS_FINAL)
    add("Random (best of 2048)", rb, runtime=time.perf_counter() - t, evals=SHOTS_FINAL)
    add("Random (mean)", W / 2.0, runtime=0.0, evals=1)       # exact expectation for 2 channels
    t = time.perf_counter(); gc, _ = greedy(w)
    add("Greedy", gc, runtime=time.perf_counter() - t, evals=n)
    t = time.perf_counter(); sc, _ = simulated_annealing(w, rng, steps=2000)
    add("Simulated Annealing", sc, runtime=time.perf_counter() - t, evals=2000)
    add("Brute force", c_min, runtime=0.0, evals=2 ** n)

    # QAOA
    for opt_name in ("cobyla", "spsa"):
        for p in P_LIST:
            r = run_qaoa(w, costs, p, opt_name, rng, restarts=5, maxiter=100,
                         shots_final=SHOTS_FINAL, c_min=c_min, backend=BACKEND)
            tag = f"QAOA p={p} {opt_name.upper()}"
            # expectation <H_C> of the optimised state (quality of the distribution)
            add(tag + " <H>", r["F"], runtime=r["runtime"], evals=r["nfev"], p=p,
                optimizer=opt_name, kind="expectation", p_opt=r["p_opt"])
            # best of 2048 samples (quality of the delivered solution)
            add(tag + " best-sample", r["best_sample_cost"], runtime=r["runtime"], evals=r["nfev"],
                p=p, optimizer=opt_name, kind="best_sample", p_opt=r["p_opt"])
    return rows


# ----------------------------------------------------------------------------
# Exp B  (convergence traces)
# ----------------------------------------------------------------------------
def exp_b_task(args):
    inst, opt_name, shots = args
    n, p = 10, 2
    pos, w = make_instance(n, inst)
    rng = np.random.default_rng(555 + inst)
    costs = cost_vector(w)
    W = w[np.triu_indices(n, 1)].sum()
    c_min, _ = brute_force(costs)
    maxiter = 200 if opt_name == "cobyla" else 100   # ~ equal number of function evaluations
    r = run_qaoa(w, costs, p, opt_name, rng, restarts=5, maxiter=maxiter, shots_opt=shots,
                 c_min=c_min, backend=BACKEND)
    curves = []
    for tr in r["traces"]:
        # normalised optimality gap of the exact energy along the run, best-so-far
        g = (tr[:, 1] * W - c_min) / (W / 2.0 - c_min)
        curves.append(g.tolist())
    return dict(inst=inst, optimizer=opt_name, shots=shots, curves=curves, final_gap=[
        optimality_gap(r["F"], W, c_min)], nfev=r["nfev"], runtime=r["runtime"])


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
COL = {"Random (mean)": "#9aa0a6", "Random (best of 2048)": "#c0a060", "Greedy": "#2a9d8f",
       "Simulated Annealing": "#e76f51", "Brute force": "k"}
PCOL = {1: "#a8c5ff", 2: "#5b8def", 3: "#1d3fae"}


def fig_floorplan(path):
    n = 10
    pos, w = make_instance(n, 0)
    rng = np.random.default_rng(1)
    costs = cost_vector(w)
    W = w[np.triu_indices(n, 1)].sum()
    c_min, opt = brute_force(costs)
    r = run_qaoa(w, costs, 3, "cobyla", rng, restarts=5, maxiter=100, c_min=c_min, backend=BACKEND)
    # recover the best sampled bitstring
    _, probs = make_evaluator(w, costs, 3, BACKEND)(r["params"])
    samples = rng.choice(len(probs), size=SHOTS_FINAL, p=probs / probs.sum())
    s_best = samples[np.argmin(costs[samples])]
    bits = bit_matrix(n)[s_best]
    s_opt = bit_matrix(n)[opt[0]]

    fig, axs = plt.subplots(1, 3, figsize=(16, 5))
    # (a) layout
    ax = axs[0]
    ax.scatter(pos[:, 0], pos[:, 1], s=260, c="#5b8def", edgecolor="k", zorder=3)
    for i, (x, y) in enumerate(pos):
        ax.text(x, y, str(i), ha="center", va="center", color="w", fontsize=9, zorder=4)
    ax.set_xlim(-3, 63); ax.set_ylim(-3, 43); ax.set_aspect("equal")
    ax.set_title("(a) AP layout, 60 m × 40 m floor"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    # (b) interference graph (edge width ~ w_ij)
    ax = axs[1]
    iu, ju = np.triu_indices(n, 1)
    wmax = w[iu, ju].max()
    for i, j in zip(iu, ju):
        if w[i, j] > 0.05:
            ax.plot(pos[[i, j], 0], pos[[i, j], 1], color="#444", lw=0.4 + 5.0 * w[i, j] / wmax,
                    alpha=0.7, zorder=1)
    ax.scatter(pos[:, 0], pos[:, 1], s=260, c="#dddddd", edgecolor="k", zorder=3)
    for i, (x, y) in enumerate(pos):
        ax.text(x, y, str(i), ha="center", va="center", fontsize=9, zorder=4)
    ax.set_xlim(-3, 63); ax.set_ylim(-3, 43); ax.set_aspect("equal")
    ax.set_title(r"(b) Interference graph (edge width $\propto w_{ij}$, $w_{ij}>0.05$)")
    # (c) channel split from QAOA
    ax = axs[2]
    for i, j in zip(iu, ju):
        if bits[i] == bits[j] and w[i, j] > 0.05:
            ax.plot(pos[[i, j], 0], pos[[i, j], 1], color="#d62828", lw=0.8 + 5.0 * w[i, j] / wmax,
                    alpha=0.9, zorder=1)
    ax.scatter(pos[:, 0], pos[:, 1], s=260, c=np.where(bits == 0, "#1d3fae", "#f4a261"),
               edgecolor="k", zorder=3)
    for i, (x, y) in enumerate(pos):
        ax.text(x, y, str(i), ha="center", va="center", color="w", fontsize=9, zorder=4)
    ax.set_xlim(-3, 63); ax.set_ylim(-3, 43); ax.set_aspect("equal")
    c_q = cost_of(w, bits)
    ax.set_title(f"(c) QAOA p=3 split. Co-channel cost {c_q/W:.3f}·W (optimum {c_min/W:.3f}·W)")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#1d3fae", label="channel group 1"),
                       Line2D([], [], marker="o", ls="", color="#f4a261", label="channel group 2"),
                       Line2D([0], [0], color="#d62828", lw=2, label="residual co-channel pair")],
              loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return dict(qaoa_cost=c_q, opt_cost=c_min, match=bool(np.isclose(c_q, c_min)))


def fig_quality(df, path):
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
    # (a) approximation ratio of the delivered solution
    ax = axs[0]
    for m, st in [("Random (mean)", "--"), ("Random (best of 2048)", "-."), ("Greedy", "-"),
                  ("Simulated Annealing", "-")]:
        g = df[df.method == m].groupby("N").ratio.agg(["mean", "std"])
        ax.errorbar(g.index, g["mean"], g["std"], ls=st, marker="o", ms=4, capsize=2, color=COL[m], label=m)
    for p in P_LIST:
        g = df[df.method == f"QAOA p={p} COBYLA best-sample"].groupby("N").ratio.agg(["mean", "std"])
        ax.errorbar(g.index, g["mean"], g["std"], marker="s", ms=5, capsize=2, color=PCOL[p], label=f"QAOA p={p} (best of 2048)")
    ax.set_xlabel("number of APs, N"); ax.set_ylabel("approximation ratio  Cut/Cut*")
    ax.set_title("(a) Delivered solution"); ax.legend(fontsize=7); ax.grid(alpha=.3); ax.set_xticks(N_LIST)
    # (b) optimality gap of the *expected* QAOA cost <H_C>
    ax = axs[1]
    for p in P_LIST:
        g = df[df.method == f"QAOA p={p} COBYLA <H>"].groupby("N").gap.agg(["mean", "std"])
        ax.errorbar(g.index, g["mean"], g["std"], marker="o", capsize=2, color=PCOL[p], label=f"p={p}")
    ax.axhline(1.0, color="gray", ls="--", label="random (G=1)")
    ax.axhline(0.0, color="k", lw=.6)
    ax.set_xlabel("number of APs, N"); ax.set_ylabel("normalised optimality gap $G$ of $\\langle H_C\\rangle$")
    ax.set_title("(b) Quality of the QAOA distribution"); ax.legend(fontsize=8); ax.grid(alpha=.3); ax.set_xticks(N_LIST)
    # (c) probability of measuring an optimal configuration
    ax = axs[2]
    for p in P_LIST:
        g = df[df.method == f"QAOA p={p} COBYLA <H>"].groupby("N").p_opt.agg(["mean", "std"])
        ax.errorbar(g.index, g["mean"], g["std"], marker="o", capsize=2, color=PCOL[p], label=f"p={p}")
    ax.plot(N_LIST, [2.0 / 2 ** n for n in N_LIST], "--", color="gray", label="uniform sampling (2/2^N)")
    ax.set_yscale("log"); ax.set_xlabel("number of APs, N"); ax.set_ylabel("P(measure an optimal split)")
    ax.set_title("(c) Probability of the optimum (both s and ~s)"); ax.legend(fontsize=8); ax.grid(alpha=.3, which="both"); ax.set_xticks(N_LIST)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_gap_vs_p(df, path):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    cmap = plt.get_cmap("viridis")
    for k, n in enumerate(N_LIST):
        ys = [df[(df.N == n) & (df.method == f"QAOA p={p} COBYLA <H>")].gap.mean() for p in P_LIST]
        es = [df[(df.N == n) & (df.method == f"QAOA p={p} COBYLA <H>")].gap.std() for p in P_LIST]
        ax.errorbar(P_LIST, ys, es, marker="o", capsize=2, color=cmap(k / (len(N_LIST) - 1)), label=f"N={n}")
    ax.set_xticks(P_LIST); ax.set_xlabel("QAOA depth p"); ax.set_ylabel("normalised optimality gap $G_p$")
    ax.set_title("Gap vs depth (COBYLA, noiseless)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_convergence(res_b, path):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    stats = {}
    for ax, shots, title in zip(axs, (None, 1024), ("exact expectation (noiseless)", "1024 shots per evaluation")):
        for opt, col in (("cobyla", "#1d3fae"), ("spsa", "#e76f51")):
            curves = [c for r in res_b if r["optimizer"] == opt and r["shots"] == shots for c in r["curves"]]
            L = max(len(c) for c in curves)
            M = np.array([np.minimum.accumulate(np.pad(c, (0, L - len(c)), mode="edge")) for c in curves])  # best-so-far
            R = np.array([np.pad(c, (0, L - len(c)), mode="edge") for c in curves])                         # raw
            x = np.arange(1, L + 1)
            mu, sd = M.mean(0), M.std(0)
            # best-so-far = min of the EXACT energy over all evaluated points (for SPSA this includes the
            # x +/- c_k*delta probes); the optimiser neither knows this value under shots nor returns that point
            ax.plot(x, mu, color=col, label=f"{opt.upper()} (best evaluated so far, exact energy, mean ± std)")
            ax.fill_between(x, mu - sd, mu + sd, color=col, alpha=.18)
            ax.plot(x, R.mean(0), color=col, ls=":", lw=1, label=f"{opt.upper()} (point being evaluated)")
            returned = [g for r in res_b if r["optimizer"] == opt and r["shots"] == shots for g in r["final_gap"]]
            stats[f"{opt}_{'exact' if shots is None else 'shots'}"] = dict(
                final_mean=float(mu[-1]), final_std=float(sd[-1]), nfev=int(L),
                returned_point_gap_best_of_5=float(np.mean(returned)),
                evals_to_G_below_0p8=int(np.argmax(mu < 0.8) + 1) if (mu < 0.8).any() else None,
                evals_to_G_below_0p7=int(np.argmax(mu < 0.7) + 1) if (mu < 0.7).any() else None)
        ax.set_title(f"N=10, p=2 — {title}"); ax.set_xlabel("objective evaluations"); ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    axs[0].set_ylabel("exact normalised optimality gap $G$")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return stats


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--backend", choices=["numpy", "qiskit"], default="numpy",
                    help="QAOA simulator (default numpy). qiskit writes to results_qiskit/")
    args = ap.parse_args()
    _set_backend(args.backend)
    global OUT
    if args.backend != "numpy":
        OUT = f"results_{args.backend}"       # keep the NumPy results untouched
    n_inst = 3 if args.quick else 20
    n_inst_b = 3 if args.quick else 10
    import os; os.makedirs(OUT, exist_ok=True)
    t0 = time.perf_counter()
    print(f"backend: {args.backend}  ->  {OUT}/", flush=True)

    with Pool(2, initializer=_set_backend, initargs=(args.backend,)) as pool:
        print(f"Exp A: {len(N_LIST)} sizes x {n_inst} instances ...", flush=True)
        rows = sum(pool.map(exp_a_task, [(n, i) for n in N_LIST for i in range(n_inst)], chunksize=1), [])
        df = pd.DataFrame(rows)
        df.to_csv(f"{OUT}/exp_a_raw.csv", index=False)
        print(f"  done in {time.perf_counter()-t0:.0f}s", flush=True)

        print("Exp B: convergence ...", flush=True)
        tasks = [(i, o, s) for i in range(n_inst_b) for o in ("cobyla", "spsa") for s in (None, 1024)]
        res_b = pool.map(exp_b_task, tasks, chunksize=1)
        json.dump(res_b, open(f"{OUT}/exp_b_traces.json", "w"))
        print(f"  done in {time.perf_counter()-t0:.0f}s", flush=True)

    # summary table
    summ = (df.groupby(["N", "method"])
              .agg(ratio_mean=("ratio", "mean"), ratio_std=("ratio", "std"),
                   gap_mean=("gap", "mean"), gap_std=("gap", "std"),
                   p_opt=("p_opt", "mean"), runtime_s=("runtime", "mean"), evals=("evals", "mean"))
              .reset_index())
    summ.to_csv(f"{OUT}/summary.csv", index=False)

    fig_quality(df, f"{OUT}/fig2_quality_vs_N.png")
    fig_gap_vs_p(df, f"{OUT}/fig3_gap_vs_p.png")
    conv = fig_convergence(res_b, f"{OUT}/fig4_convergence.png")
    ex = fig_floorplan(f"{OUT}/fig1_floorplan_graph_split.png")
    json.dump(dict(convergence=conv, example=ex, alpha=ALPHA, shadow_db=SHADOW_DB, n_inst=n_inst),
              open(f"{OUT}/extra_stats.json", "w"), indent=1)
    print("total", f"{time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
