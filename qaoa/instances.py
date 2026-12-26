"""
Problem instances shared by all experiments: the same (n, inst) always gives the same floor plan.
make_graph builds it as a networkx.Graph, make_instance gives the (pos, w) arrays the solvers use.
"""
import numpy as np

from qaoa.core import make_floorplan, interference_graph, graph_to_weights, graph_positions

ALPHA = 3.0            # indoor path-loss exponent (assumption, state it in the report)
SHADOW_DB = 0.0        # log-normal shadowing sigma (dB); 0 = off


def make_graph(n, inst):
    """Interference graph (networkx.Graph) of floor plan `inst` with n APs."""
    rng = np.random.default_rng(1000 * n + inst)
    pos = make_floorplan(n, rng)
    return interference_graph(pos, alpha=ALPHA, shadow_sigma_db=SHADOW_DB, rng=rng)


def make_instance(n, inst):
    """The same floor plan as make_graph(n, inst), as arrays: positions (n, 2) and weights w (n, n)."""
    G = make_graph(n, inst)
    return graph_positions(G), graph_to_weights(G)
