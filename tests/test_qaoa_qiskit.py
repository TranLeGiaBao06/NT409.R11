"""
Checks that the Qiskit QAOA circuit reproduces core.py's NumPy simulator.
Run:  python -m tests.test_qaoa_qiskit     (or: python -m pytest tests)
"""
import os, sys
if not __package__:   # run as a file (e.g. VS Code Run button): make the project root importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from qaoa.core import (make_floorplan, interference_graph, graph_to_weights, cost_vector, qaoa_expectation)
from qaoa.qaoa_qiskit import QiskitQAOA

TOL = 1e-8


def _instance(n, seed):
    rng = np.random.default_rng(seed)
    w = graph_to_weights(interference_graph(make_floorplan(n, rng), alpha=3.0))
    return w, cost_vector(w), rng


def test_expectation_matches_numpy():
    worst = 0.0
    for seed, n in enumerate([4, 5, 6, 7, 8]):          # 5 random floor plans
        w, costs, rng = _instance(n, 100 + seed)
        for p in (1, 2, 3):
            q = QiskitQAOA(w, p)
            for _ in range(3):                           # a few random parameter sets
                x = np.concatenate([rng.uniform(0, 1.0, p), rng.uniform(0, np.pi / 2, p)])
                e_np, probs_np = qaoa_expectation(costs, n, x, p)
                e_qk = q.expectation(x)
                d = abs(e_np - e_qk)
                worst = max(worst, d)
                assert d < TOL, f"n={n} p={p}: numpy {e_np} vs qiskit {e_qk} (diff {d:.2e})"
                # the full distribution must agree too (checks the qubit-order mapping)
                assert np.abs(probs_np - q.probs(x)).max() < TOL
    print(f"max |<H_C>_numpy - <H_C>_qiskit| = {worst:.2e}")


def test_zero_angles_give_W_over_2():
    w, costs, _ = _instance(6, 7)
    W = w[np.triu_indices(6, 1)].sum()
    assert abs(QiskitQAOA(w, 2).expectation(np.zeros(4)) - W / 2) < TOL


def test_aer_without_noise_matches_numpy():
    from qaoa.qaoa_qiskit import NoisyQAOA
    w, costs, rng = _instance(6, 11)
    for p in (1, 2, 3):
        x = np.concatenate([rng.uniform(0, 1.0, p), rng.uniform(0, np.pi / 2, p)])
        assert abs(NoisyQAOA(w, p, 0.0, 0.0).expectation(x) - qaoa_expectation(costs, 6, x, p)[0]) < TOL


def test_noise_degrades_and_keeps_trace():
    from qaoa.qaoa_qiskit import NoisyQAOA
    w, costs, rng = _instance(6, 11)
    p = 2
    x = np.array([0.6, 0.9, 0.5, 0.3])
    ideal = qaoa_expectation(costs, 6, x, p)[0]
    noisy = NoisyQAOA(w, p, 0.001, 0.01)
    pr = noisy.probs(x)
    assert abs(pr.sum() - 1) < 1e-9
    assert abs(noisy.expectation(x) - ideal) > 1e-4          # noise changes the result
    W = w[np.triu_indices(6, 1)].sum()
    assert abs(NoisyQAOA(w, p, 0.001, 0.01).expectation(np.zeros(4)) - W / 2) < 1e-9


if __name__ == "__main__":
    test_expectation_matches_numpy()
    test_zero_angles_give_W_over_2()
    test_aer_without_noise_matches_numpy()
    test_noise_degrades_and_keeps_trace()
    print("OK")
