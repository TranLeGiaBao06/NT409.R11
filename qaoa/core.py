"""
Core library: QAOA Max-Cut for 2-channel Wi-Fi/5G channel allocation.

Contents
  1. Floor plan + interference graph   (path-loss model, built as a networkx.Graph)
  2. Cost vector over all 2^N configs  (diagonal of the Cost Hamiltonian)
  3. Exact brute force (ground truth)
  4. Classical baselines: Random Sampling, Greedy, Simulated Annealing
  5. QAOA statevector simulator (pure NumPy, no Qiskit needed)
  6. Optimisers: COBYLA (SciPy) and SPSA (own implementation) with trace logging
  7. Metrics: approximation ratio, normalised optimality gap

Conventions
  - Two channel groups => one qubit per AP, bit b_i in {0,1} is the channel of AP i.
  - Co-channel interference cost:  C(b) = sum_{i<j} w_ij * [b_i == b_j]
    Cost Hamiltonian:  H_C = sum_{i<j} (w_ij/2) Z_i Z_j + W/2 * I,   W = sum w_ij
    => minimising C  <=>  maximising the cut weight  (Max-Cut).
  - Weights are scaled so that mean(w_ij) = 1, so QAOA angles have a stable scale.
"""
import time
import networkx as nx
import numpy as np
from scipy.optimize import minimize

# ----------------------------------------------------------------------------
# 1. Floor plan and interference graph
# ----------------------------------------------------------------------------

def make_floorplan(n_ap, rng, area=(60.0, 40.0), min_dist=4.0, max_tries=10000):
    """Random AP positions in a rectangular floor (metres), with a minimum spacing."""
    pts = []
    tries = 0
    while len(pts) < n_ap:
        tries += 1
        if tries > max_tries:
            raise RuntimeError("cannot place APs with this min_dist")
        p = rng.uniform([0, 0], area)
        if all(np.hypot(*(p - q)) >= min_dist for q in pts):
            pts.append(p)
    return np.array(pts)


def interference_weights(pos, alpha=3.0, d0=1.0, shadow_sigma_db=0.0, rng=None):
    """
    w_ij proportional to received co-channel power under a log-distance path-loss model
        P_rx ~ (d_ij / d0)^(-alpha)  [* 10^(X/10), X ~ N(0, sigma^2) shadowing, optional]
    Result is symmetric, zero diagonal, scaled so that mean off-diagonal weight = 1.
    """
    n = len(pos)
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    iu = np.triu_indices(n, 1)
    w = np.zeros((n, n))
    w[iu] = (d[iu] / d0) ** (-alpha)
    if shadow_sigma_db > 0:
        shadow = 10 ** (rng.normal(0, shadow_sigma_db, size=len(iu[0])) / 10.0)
        w[iu] *= shadow
    w = w + w.T
    w /= w[iu].mean()
    return w


def interference_graph(pos, alpha=3.0, d0=1.0, shadow_sigma_db=0.0, rng=None):
    """
    The interference graph as a networkx.Graph:
      node i      = AP i, attribute "pos" = (x, y) in metres
      edge (i, j) = every pair of APs (complete graph: every pair interferes, however weakly),
                    attribute "weight" = w_ij from interference_weights, "distance" = d_ij in metres
    """
    w = interference_weights(pos, alpha=alpha, d0=d0, shadow_sigma_db=shadow_sigma_db, rng=rng)
    G = nx.Graph()
    for i, (x, y) in enumerate(pos):
        G.add_node(i, pos=(float(x), float(y)))
    for i, j in zip(*np.triu_indices(len(pos), 1)):
        G.add_edge(int(i), int(j), weight=float(w[i, j]), distance=float(np.hypot(*(pos[i] - pos[j]))))
    return G


def graph_to_weights(G):
    """Weight matrix w of the graph (symmetric, zero diagonal, row/column i = node i).
    The solvers and the QAOA simulator work on this matrix: it is much faster than the graph object."""
    return nx.to_numpy_array(G, nodelist=list(range(G.number_of_nodes())), weight="weight")


def graph_positions(G):
    """(n, 2) array of the node positions in metres, row i = node i."""
    return np.array([G.nodes[i]["pos"] for i in range(G.number_of_nodes())])


def cut_value(G, bits):
    """Weight of the cut between channel 0 and channel 1, computed by networkx.
    Equals W - C(bits): every pair on different channels is cut, every pair on the same channel is not."""
    return nx.cut_size(G, [i for i, b in enumerate(bits) if b == 0], weight="weight")


# ----------------------------------------------------------------------------
# 2. Cost over all configurations
# ----------------------------------------------------------------------------

def bit_matrix(n):
    """(2^n, n) matrix of bits. Row index s, column i = bit of AP i (AP 0 = most significant)."""
    s = np.arange(2 ** n, dtype=np.int64)
    return ((s[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1).astype(np.int8)


def cost_vector(w):
    """C[s] = sum_{i<j} w_ij [b_i == b_j] for every s in 0..2^n-1 (the diagonal of H_C)."""
    n = len(w)
    B = bit_matrix(n)
    iu, ju = np.triu_indices(n, 1)
    same = (B[:, iu] == B[:, ju])            # (2^n, n_pairs)
    return same.astype(np.float64) @ w[iu, ju]


def cost_of(w, bits):
    bits = np.asarray(bits)
    same = bits[:, None] == bits[None, :]
    return 0.5 * float((w * same).sum())  # diagonal of w is 0


# ----------------------------------------------------------------------------
# 3. Ground truth
# ----------------------------------------------------------------------------

def brute_force(costs):
    """Return (C_min, list of optimal indices). Both s and ~s are optimal (symmetry)."""
    cmin = costs.min()
    opt = np.flatnonzero(costs <= cmin + 1e-12)
    return cmin, opt


# ----------------------------------------------------------------------------
# 4. Classical baselines
# ----------------------------------------------------------------------------

def random_sampling(w, rng, k=1):
    """Draw k uniform random assignments. Returns (best_cost, mean_cost, evaluations)."""
    n = len(w)
    cs = np.array([cost_of(w, rng.integers(0, 2, n)) for _ in range(k)])
    return cs.min(), cs.mean(), k


def greedy(w):
    """
    Place APs one by one (in decreasing weighted-degree order) on the channel that adds the
    least interference with the APs already placed. Ties -> channel 0.
    """
    n = len(w)
    order = np.argsort(-w.sum(1))
    bits = -np.ones(n, dtype=int)
    for i in order:
        add = [sum(w[i, j] for j in range(n) if bits[j] == c) for c in (0, 1)]
        bits[i] = 0 if add[0] <= add[1] else 1
    return cost_of(w, bits), bits


def simulated_annealing(w, rng, steps=2000, t0=1.0, t_end=0.01):
    """Single-flip Metropolis SA with geometric cooling. Cost delta is computed locally."""
    n = len(w)
    bits = rng.integers(0, 2, n)
    cur = cost_of(w, bits)
    best, best_bits = cur, bits.copy()
    eta = (t_end / t0) ** (1.0 / steps)
    t = t0
    for _ in range(steps):
        i = rng.integers(n)
        same_w = w[i][bits == bits[i]].sum() - w[i, i]      # interference now
        diff_w = w[i][bits != bits[i]].sum()                # interference after flipping
        delta = diff_w - same_w
        if delta <= 0 or rng.random() < np.exp(-delta / t):
            bits[i] ^= 1
            cur += delta
            if cur < best - 1e-12:
                best, best_bits = cur, bits.copy()
        t *= eta
    return best, best_bits


# ----------------------------------------------------------------------------
# 5. QAOA statevector simulator
# ----------------------------------------------------------------------------

def qaoa_state(costs, n, gammas, betas):
    """
    |psi_p> = prod_l  U_M(beta_l) U_C(gamma_l) |+>^n
      U_C(g) = exp(-i g H_C)   -> diagonal phase exp(-i g C[s])
      U_M(b) = prod_i exp(-i b X_i) = RX(2b) on every qubit
    """
    psi = np.full(2 ** n, 1.0 / np.sqrt(2 ** n), dtype=np.complex128)
    shape = (2,) * n
    for g, b in zip(gammas, betas):
        psi = psi * np.exp(-1j * g * costs)
        t = psi.reshape(shape)
        c, s = np.cos(b), -1j * np.sin(b)
        for ax in range(n):
            t = c * t + s * np.flip(t, axis=ax)
        psi = t.reshape(-1)
    return psi


def qaoa_expectation(costs, n, params, p):
    gammas, betas = params[:p], params[p:]
    psi = qaoa_state(costs, n, gammas, betas)
    probs = np.abs(psi) ** 2
    return float(probs @ costs), probs


# ----------------------------------------------------------------------------
# 6. Optimisers with trace logging
# ----------------------------------------------------------------------------

class Objective:
    """
    Wraps the QAOA energy so every call is logged.
      shots=None  -> exact expectation (noiseless statevector)
      shots=M     -> the optimiser sees an M-shot estimate of <H_C> (finite-sampling noise)
    The *exact* normalised cost is always logged too, so traces are comparable.
    Cost is divided by W so values are in [0,1] (random assignment ~ 0.5).
    """

    def __init__(self, costs, n, p, w_total, rng, shots=None, evaluate=None):
        self.costs, self.n, self.p, self.W = costs, n, p, w_total
        self.rng, self.shots = rng, shots
        # evaluate(params) -> (<H_C>, probs); defaults to the NumPy simulator
        self.evaluate = evaluate or (lambda x: qaoa_expectation(costs, n, x, p))
        self.trace = []          # (nfev, exact_norm_cost)
        self.nfev = 0

    def __call__(self, params):
        exact, probs = self.evaluate(params)
        self.nfev += 1
        self.trace.append((self.nfev, exact / self.W))
        if self.shots is None:
            return exact / self.W
        probs = probs / probs.sum()
        idx = self.rng.choice(len(probs), size=self.shots, p=probs)
        return float(self.costs[idx].mean() / self.W)


def run_cobyla(obj, x0, maxiter=100, rhobeg=0.5):
    res = minimize(obj, x0, method="COBYLA", options=dict(maxiter=maxiter, rhobeg=rhobeg))
    return res.x


def run_spsa(obj, x0, rng, maxiter=100, a_target=0.15, c=0.15, alpha=0.602, gamma=0.101):
    """
    Spall's SPSA. 2 objective calls per iteration.
      a_k = a / (k+1+A)^alpha,  c_k = c / (k+1)^gamma,  A = 0.1*maxiter
    `a` is calibrated from 5 gradient estimates at x0 so the first step has size ~ a_target
    (the calibration calls are counted in obj.nfev).
    """
    A = 0.1 * maxiter
    x = np.array(x0, dtype=float)

    def grad(xk, ck):
        delta = rng.choice([-1.0, 1.0], size=len(xk))
        return (obj(xk + ck * delta) - obj(xk - ck * delta)) / (2 * ck) * (1.0 / delta)

    gmag = np.mean([np.abs(grad(x, c)).mean() for _ in range(5)])
    a = a_target * (A + 1) ** alpha / max(gmag, 1e-8)
    for k in range(maxiter):
        ak = a / (k + 1 + A) ** alpha
        ck = c / (k + 1) ** gamma
        x = x - ak * grad(x, ck)
    return x


# ----------------------------------------------------------------------------
# 7. A full QAOA experiment on one instance
# ----------------------------------------------------------------------------

def make_evaluator(w, costs, p, backend="numpy"):
    """Return evaluate(params) -> (<H_C>, probs) for the chosen simulator backend."""
    n = len(w)
    if backend == "numpy":
        return lambda x: qaoa_expectation(costs, n, x, p)
    if backend == "qiskit":
        from qaoa.qaoa_qiskit import QiskitQAOA          # lazy: Qiskit is optional for the numpy path
        q = QiskitQAOA(w, p)

        def evaluate(x):
            probs = q.probs(x)
            return float(probs @ costs), probs
        return evaluate
    raise ValueError(f"unknown backend {backend!r}")


def run_qaoa(w, costs, p, optimizer, rng, restarts=5, maxiter=100, shots_opt=None,
             shots_final=2048, c_min=None, backend="numpy"):
    """
    Multi-start QAOA. For each random initialisation run the optimiser, evaluate the exact
    final energy, keep the best restart. Returns a dict of results + all traces.
    backend: "numpy" (core.qaoa_state) or "qiskit" (qaoa_qiskit circuit + Statevector).
    """
    n = len(w)
    evaluate = make_evaluator(w, costs, p, backend)
    W = w[np.triu_indices(n, 1)].sum()
    best = None
    traces = []
    nfev_total = 0
    t0 = time.perf_counter()
    for _ in range(restarts):
        x0 = np.concatenate([rng.uniform(0, 1.0, p), rng.uniform(0, np.pi / 2, p)])
        obj = Objective(costs, n, p, W, rng, shots=shots_opt, evaluate=evaluate)
        if optimizer == "cobyla":
            x = run_cobyla(obj, x0, maxiter=maxiter)
        elif optimizer == "spsa":
            x = run_spsa(obj, x0, rng, maxiter=maxiter)
        else:
            raise ValueError(optimizer)
        e_exact, probs = evaluate(x)
        traces.append(np.array(obj.trace))
        nfev_total += obj.nfev
        if best is None or e_exact < best["F"]:
            best = dict(F=e_exact, x=x, probs=probs)
    runtime = time.perf_counter() - t0

    probs = best["probs"] / best["probs"].sum()
    samples = rng.choice(len(probs), size=shots_final, p=probs)
    best_sample_cost = float(costs[samples].min())
    out = dict(
        p=p, optimizer=optimizer, F=best["F"], F_norm=best["F"] / W, params=best["x"],
        best_sample_cost=best_sample_cost, nfev=nfev_total, runtime=runtime, traces=traces,
    )
    if c_min is not None:
        out["p_opt"] = float(probs[costs <= c_min + 1e-9].sum())
    return out


# ----------------------------------------------------------------------------
# 8. Metrics
# ----------------------------------------------------------------------------

def approx_ratio(cost, W, c_min):
    """Max-Cut approximation ratio  Cut(s)/Cut* = (W - C)/(W - C*)  in [0,1]."""
    return (W - cost) / (W - c_min)


def optimality_gap(cost, W, c_min):
    """G = (C - C*) / (C_rand - C*), C_rand = W/2 exactly for 2 channels. 0 = optimal, 1 = as bad as random."""
    return (cost - c_min) / (W / 2.0 - c_min)
