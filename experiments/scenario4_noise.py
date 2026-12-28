"""
Scenario 4 - Effect of gate noise.
N = 8 and 10 APs, p = 1, 2, 3, 20 floor plans.
  1. The angles are optimised without noise (same seeds and budget as scenarios 2 and 3).
  2. The same angles are run on the Qiskit circuit with depolarizing gate noise at two levels
     (Aer density matrix, exact probabilities: no shot noise):
       kingston    median gate errors of ibm_kingston (Heron r2), see KINGSTON_* below
       literature  0.1 % per 1-qubit gate and 1 % per 2-qubit gate, noise model I of
                   Jing, Wang, Li, arXiv:2204.00738 (used here as the pessimistic case)
  3. The noisy circuits are also measured with 4000 shots, as on a real device, to check that the
     measured values agree with the exact ones.

Usage (from the project root; needs qiskit and qiskit-aer):
    python experiments/scenario4_noise.py            # full run
    python experiments/scenario4_noise.py --quick    # short test, separate output folder
    python experiments/scenario4_noise.py --plot-only   # redraw the figure from the saved results
Results are written to  results/scenario4_noise/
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
N_LIST = [8, 10]        # numbers of APs
P_LIST = [1, 2, 3]      # QAOA depths
N_PLANS = 20            # number of random floor plans per N
RESTARTS = 20           # random initialisations of the angles
MAXITER = 1000          # COBYLA limit
SHOTS = 4000            # measurements of the noisy circuits

# Median average gate errors over the whole chip, FakeKingston snapshot in qiskit-ibm-runtime 0.50.0,
# calibration date 2026-04-15.
KINGSTON_SX, KINGSTON_CZ = 2.36e-4, 1.83e-3


def kingston_depolarizing():
    """
    Convert the average gate errors r to depolarizing parameters: r = lambda * (1 - 1/2^k) for k qubits.
      RZZ compiles to two CZ gates, H and RX to at most two SX gates.
    Not included: the 1-qubit gates inside the compiled RZZ, SWAP routing, decoherence while idle and readout
    errors, so a real run on the device would be worse than this model.
    """
    sx, cz = KINGSTON_SX * 2, KINGSTON_CZ * 4 / 3
    return 1 - (1 - sx) ** 2, 1 - (1 - cz) ** 2


# depolarizing parameters: (per 1-qubit gate h / rx, per rzz gate)
NOISE = {"kingston": kingston_depolarizing(), "literature": (0.001, 0.01)}
STYLE = {"noiseless": ("#257de0", "o", "Noiseless"),
         "kingston": ("#f2a600", "s", "Kingston-like noise"),
         "literature": ("#d1481a", "^", "Literature noise (0.1% / 1%)")}


def measured_probabilities(w, p, params, noise, shots, seed):
    """Measure the noisy circuit `shots` times; frequencies in the bit order of core.py."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    from qaoa.qaoa_qiskit import depolarizing_noise_model, qaoa_circuit
    circuit = qaoa_circuit(w, p)
    values = {q: float(params[(0 if q.name.startswith("gamma") else p) + int(q.name.split("[")[1][:-1])])
              for q in circuit.parameters}
    circuit = circuit.assign_parameters(values)
    circuit.measure_all()
    sim = AerSimulator(method="density_matrix", noise_model=depolarizing_noise_model(*noise))
    counts = sim.run(transpile(circuit, sim, optimization_level=0), shots=shots,
                     seed_simulator=seed).result().get_counts()
    freq = np.zeros(2 ** len(w))
    for bits, k in counts.items():
        freq[int(bits, 2)] = k / shots
    return freq


def run_task(task):
    """One floor plan at one depth: optimise without noise, then evaluate the same angles with noise."""
    from qaoa.qaoa_qiskit import NoisyQAOA
    n, inst, p, restarts, maxiter = task
    _, w = make_instance(n, inst)                            # shared floor plans, seed 1000*N + inst
    costs = core.cost_vector(w)
    W = w[np.triu_indices(n, 1)].sum()
    c_min, _ = core.brute_force(costs)
    rng = np.random.default_rng([2, n, inst, p])             # same seed as scenarios 2 and 3
    r = core.run_qaoa(w, costs, p, "cobyla", rng, restarts=restarts, maxiter=maxiter, c_min=c_min)
    params = r["params"]

    _, ideal = core.qaoa_expectation(costs, n, params, p)
    distributions = {"noiseless": ideal}
    for name, noise in NOISE.items():
        distributions[name] = NoisyQAOA(w, p, p1=noise[0], p2=noise[1]).probs(params)
        distributions[f"{name}_shots"] = measured_probabilities(w, p, params, noise, SHOTS,
                                                                seed=1000 * n + 10 * inst + p)
    row = dict(N=n, floor_plan=inst, p=p, two_qubit_gates=p * n * (n - 1) // 2)
    for name, probs in distributions.items():
        row[f"gap_{name}"] = core.optimality_gap(float(probs @ costs), W, c_min)
        row[f"p_opt_{name}"] = float(probs[costs <= c_min + 1e-9].sum())
    row["gammas"] = " ".join(f"{v:.6f}" for v in params[:p])
    row["betas"] = " ".join(f"{v:.6f}" for v in params[p:])
    return row


def column(rows, n, p, key):
    """Values of one cell (N, p), ordered by floor plan."""
    return np.array([r[key] for r in rows if r["N"] == n and r["p"] == p])


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, path, n_plans):
    fig, axes = plt.subplots(2, len(N_LIST), figsize=(10.4, 7.6), dpi=200)
    panels = [("gap", 1, "Optimality gap (lower is better)"), ("p_opt", 100, "P_opt (higher is better)")]
    x = np.array(P_LIST, dtype=float)
    gap_top = max(column(rows, n, p, f"gap_{c}").mean() + column(rows, n, p, f"gap_{c}").std(ddof=1)
                  for n in N_LIST for p in P_LIST for c in STYLE)
    for i, (key, scale, ylabel) in enumerate(panels):
        for j, n in enumerate(N_LIST):
            ax = axes[i, j]
            for k, (name, (color, marker, label)) in enumerate(STYLE.items()):
                values = [column(rows, n, p, f"{key}_{name}") * scale for p in P_LIST]
                mean = np.array([v.mean() for v in values])
                sd = np.array([v.std(ddof=1) for v in values])
                ax.errorbar(x + (k - 1) * 0.06, mean, yerr=[np.minimum(sd, mean), sd], color=color, marker=marker,
                            markersize=7, linewidth=2, elinewidth=1, capsize=3, label=label)
            ax.set_xticks(P_LIST, [f"p = {p}\n{p * n * (n - 1) // 2} RZZ gates" for p in P_LIST])
            ax.set_xlim(P_LIST[0] - 0.35, P_LIST[-1] + 0.35)
            ax.set_title(f"N = {n}", loc="left", fontsize=10.5)
            if key == "gap":                                 # same scale for both N
                ax.set_ylim(0, 1.05 * gap_top)
            else:                                            # own scale: P_opt is much smaller at N = 10
                ax.set_ylim(bottom=0)
                ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}%")
            if j == 0:
                ax.set_ylabel(ylabel)
            ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(length=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, fontsize=9.5, loc="lower center", bbox_to_anchor=(0.5, 0))
    fig.suptitle("Scenario 4. Effect of gate noise", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.94, f"Mean of {n_plans} floor plans; error bars show the standard deviation. "
             "Same angles in all three cases.", fontsize=9, color="#55544f")
    fig.tight_layout(rect=(0, 0.04, 1, 0.945))
    fig.savefig(path)
    plt.close(fig)


def redraw(out):
    """Redraw the figure from per_floor_plan.csv without running anything again."""
    with open(out / "per_floor_plan.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in row:
            if key in ("N", "p", "floor_plan"):
                row[key] = int(row[key])
            elif key.startswith(("gap_", "p_opt_")):
                row[key] = float(row[key])
    plot(rows, out / "noise_effect.png", len({r["floor_plan"] for r in rows}))
    print(f"Figure redrawn: {out / 'noise_effect.png'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="short test: 4 floor plans, 3 restarts, maxiter 100")
    parser.add_argument("--plot-only", action="store_true", help="redraw the figure from the saved CSV file")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    n_plans, restarts, maxiter = (4, 3, 100) if args.quick else (N_PLANS, RESTARTS, MAXITER)
    out = ROOT / "results" / ("scenario4_noise_quick" if args.quick else "scenario4_noise")
    if args.plot_only:
        redraw(out)
        return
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
            row = dict(N=n, p=p, two_qubit_gates=p * n * (n - 1) // 2)
            for name in ["noiseless"] + [m + end for m in NOISE for end in ("", "_shots")]:
                for key in ("gap", "p_opt"):
                    v = column(rows, n, p, f"{key}_{name}")
                    row[f"{key}_{name}_mean"], row[f"{key}_{name}_std"] = v.mean(), v.std(ddof=1)
            for name in NOISE:                               # paired: same floor plan, same angles
                increase = column(rows, n, p, f"gap_{name}") - column(rows, n, p, "gap_noiseless")
                row[f"gap_increase_{name}_mean"] = increase.mean()
                row[f"gap_increase_{name}_sem"] = increase.std(ddof=1) / np.sqrt(len(increase))
            summary.append(row)

    write_csv(out / "per_floor_plan.csv", rows)
    write_csv(out / "summary.csv", summary)
    plot(rows, out / "noise_effect.png", n_plans)
    import qiskit
    import qiskit_aer
    (out / "config.txt").write_text(
        f"N = {N_LIST}\np = {P_LIST}\nfloor plans = {n_plans} per N\nfloor-plan seed = 1000*N + inst\n"
        f"QAOA seed = [2, N, inst, p] (same as scenarios 2 and 3)\n"
        f"alpha = {ALPHA}, shadowing = {SHADOW_DB} dB\n"
        f"angles optimised without noise: COBYLA, maxiter = {maxiter}, rhobeg = 0.5, restarts = {restarts}\n"
        + "".join(f"noise '{m}': depolarizing, lambda = {a:.3e} (h, rx), {b:.3e} (rzz)\n" for m, (a, b) in NOISE.items())
        + f"kingston source: FakeKingston, qiskit-ibm-runtime 0.50.0, calibration 2026-04-15, chip medians "
        f"SX {KINGSTON_SX}, CZ {KINGSTON_CZ}; rzz = 2 CZ, h and rx = 2 SX\n"
        f"literature source: noise model I of arXiv:2204.00738\n"
        f"simulation: Aer density matrix, plus {SHOTS} measured shots as a check\n"
        f"python = {sys.version.split()[0]}, numpy = {np.__version__}, qiskit = {qiskit.__version__}, "
        f"qiskit-aer = {qiskit_aer.__version__}\n", encoding="utf-8")

    for key, fmt in (("gap", ".3f"), ("p_opt", ".2%")):
        print(f"\n{key}\n{'N':>3}{'p':>3}{'RZZ':>5}{'noiseless':>11}{'kingston':>10}{'(shots)':>9}{'literature':>12}{'(shots)':>9}")
        for r in summary:
            print(f"{r['N']:>3}{r['p']:>3}{r['two_qubit_gates']:>5}{r[key + '_noiseless_mean']:>11{fmt}}"
                  f"{r[key + '_kingston_mean']:>10{fmt}}{r[key + '_kingston_shots_mean']:>9{fmt}}"
                  f"{r[key + '_literature_mean']:>12{fmt}}{r[key + '_literature_shots_mean']:>9{fmt}}")
    print(f"\nDone in {time.perf_counter() - t0:.0f} s. Results saved to: {out}")


if __name__ == "__main__":
    main()