"""
Checks the networkx interference graph against the matrix formulation used by the solvers.
Run:  python -m tests.test_graph   (or the Run button, or: python -m pytest tests)
"""
import os, sys
if not __package__:   # run as a file (e.g. VS Code Run button): make the project root importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import networkx as nx

from qaoa.core import (make_floorplan, interference_weights, interference_graph, graph_to_weights,
                       graph_positions, cut_value, cost_vector, cost_of, bit_matrix, brute_force)
from qaoa.instances import make_graph, make_instance, ALPHA, SHADOW_DB


def test_graph_is_complete_with_attributes():
    for n in (6, 8, 10, 12):
        G = make_graph(n, 0)
        assert G.number_of_nodes() == n and G.number_of_edges() == n * (n - 1) // 2
        assert nx.is_connected(G) and nx.number_of_selfloops(G) == 0
        for i, j, d in G.edges(data=True):
            pi, pj = np.array(G.nodes[i]["pos"]), np.array(G.nodes[j]["pos"])
            assert d["weight"] > 0 and abs(d["distance"] - np.hypot(*(pi - pj))) < 1e-12
            assert d["distance"] >= 4.0 - 1e-12                      # min spacing of make_floorplan


def test_weights_identical_to_direct_formula():
    """The matrix taken from the graph is bit-for-bit the one interference_weights returns,
    so every result computed before the switch to networkx stays valid."""
    for n in (6, 8, 10, 12):
        for inst in range(20):
            rng = np.random.default_rng(1000 * n + inst)
            pos = make_floorplan(n, rng)
            w_old = interference_weights(pos, alpha=ALPHA, shadow_sigma_db=SHADOW_DB, rng=rng)
            pos_new, w_new = make_instance(n, inst)
            assert np.array_equal(w_new, w_old) and np.array_equal(pos_new, pos)
    for alpha in (2.5, 3.7):                                          # Exp F settings, with shadowing
        for shadow in (0.0, 4.0):
            a, b = np.random.default_rng(7), np.random.default_rng(7)
            pa, pb = make_floorplan(8, a), make_floorplan(8, b)
            assert np.array_equal(graph_to_weights(interference_graph(pa, alpha, shadow_sigma_db=shadow, rng=a)),
                                  interference_weights(pb, alpha, shadow_sigma_db=shadow, rng=b))


def test_cut_value_equals_W_minus_cost():
    rng = np.random.default_rng(0)
    for n in (6, 9, 12):
        G = make_graph(n, 3)
        w = graph_to_weights(G)
        W = w[np.triu_indices(n, 1)].sum()
        for _ in range(50):
            bits = rng.integers(0, 2, n)
            assert abs(cut_value(G, bits) - (W - cost_of(w, bits))) < 1e-9


def test_max_cut_by_brute_force_over_the_graph():
    """Max cut found by enumerating every split with networkx = W - C_min of the solvers' brute force."""
    for n in (6, 8, 10):
        G = make_graph(n, 1)
        w = graph_to_weights(G)
        W = w[np.triu_indices(n, 1)].sum()
        c_min, opt = brute_force(cost_vector(w))
        cuts = [cut_value(G, b) for b in bit_matrix(n)]
        assert abs(max(cuts) - (W - c_min)) < 1e-9
        assert set(np.flatnonzero(np.isclose(cuts, max(cuts)))) == set(opt)


def test_positions_roundtrip():
    G = make_graph(10, 5)
    assert np.array_equal(graph_positions(G), make_instance(10, 5)[0])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("OK")
