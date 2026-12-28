"""
QAOA Max-Cut circuit built with Qiskit, equivalent to the NumPy simulator in core.py.

  H_C = sum_{i<j} (w_ij/2) Z_i Z_j + W/2 * I
  U_C(gamma) = exp(-i gamma H_C)  ->  RZZ(gamma * w_ij) on every edge (the W/2 term is a global phase)
  U_M(beta)  = RX(2 beta) on every qubit
  |psi_p> = prod_l U_M(beta_l) U_C(gamma_l) H^{(x)n} |0>

Qubit order: core.py has AP 0 as the most significant bit of the state index, Qiskit is
little-endian, so AP i is mapped to qubit n-1-i. With this map the Qiskit statevector has the
same index convention as core.py (probs and cost vectors can be used interchangeably).
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector, SparsePauliOp


def qaoa_circuit(w, p):
    """Parametrised QAOA circuit. Parameters: gamma[0..p-1], beta[0..p-1]."""
    n = len(w)
    gamma, beta = ParameterVector("gamma", p), ParameterVector("beta", p)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for l in range(p):
        for i in range(n):
            for j in range(i + 1, n):
                qc.rzz(gamma[l] * float(w[i, j]), n - 1 - i, n - 1 - j)
        for q in range(n):
            qc.rx(2 * beta[l], q)
    return qc


def cost_hamiltonian(w):
    """H_C as a SparsePauliOp (includes the W/2 identity term), same qubit map as the circuit."""
    n = len(w)
    terms = [("I" * n, 0.5 * float(w[np.triu_indices(n, 1)].sum()))]
    for i in range(n):
        for j in range(i + 1, n):
            label = ["I"] * n
            label[i] = label[j] = "Z"          # Pauli string is written qubit n-1 .. 0 = AP 0 .. n-1
            terms.append(("".join(label), 0.5 * float(w[i, j])))
    return SparsePauliOp.from_list(terms)


def depolarizing_noise_model(p1=0.001, p2=0.01):
    """Depolarizing error after every 1-qubit gate (h, rx) with prob p1 and after every
    2-qubit gate (rzz) with prob p2. One RZZ is treated as ONE two-qubit gate (a hardware
    that implements RZZ as 2 CX would see roughly twice this error per edge)."""
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    nm = NoiseModel(basis_gates=["h", "rx", "rzz"])
    if p1 > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["h", "rx"])
    if p2 > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["rzz"])
    return nm


class NoisyQAOA:
    """
    QAOA under gate noise via qiskit-aer's exact density-matrix simulation (no shot noise).
    Same interface as QiskitQAOA: probs(params) -> output distribution (core.py bit order),
    expectation(params) -> <H_C> = sum_s probs[s] * C[s].
    """

    def __init__(self, w, p, p1=0.001, p2=0.01):
        from qiskit import transpile
        from qiskit_aer import AerSimulator
        from qiskit_aer.library import save_probabilities
        from qaoa.core import cost_vector
        self.w, self.p = np.asarray(w), p
        self.costs = cost_vector(self.w)
        self.sim = AerSimulator(method="density_matrix", noise_model=depolarizing_noise_model(p1, p2))
        qc = qaoa_circuit(w, p)
        qc.save_probabilities()
        self.circuit = transpile(qc, self.sim, optimization_level=0)
        self.params = list(self.circuit.parameters)

    def probs(self, params):
        gammas, betas = params[:self.p], params[self.p:]
        values = {}
        for prm in self.params:
            name, idx = prm.name.rstrip("]").split("[")
            values[prm] = float((gammas if name == "gamma" else betas)[int(idx)])
        bound = self.circuit.assign_parameters(values)
        res = self.sim.run(bound).result()
        return np.asarray(res.data(0)["probabilities"])

    def expectation(self, params):
        return float(self.probs(params) @ self.costs)


class QiskitQAOA:
    """Caches the circuit for one (w, p); evaluates statevector / probabilities / <H_C>."""

    def __init__(self, w, p):
        self.w, self.p = np.asarray(w), p
        self.circuit = qaoa_circuit(w, p)
        self.params = list(self.circuit.parameters)   # sorted: beta[..], gamma[..]
        self.hamiltonian = None

    def statevector(self, params):
        gammas, betas = params[:self.p], params[self.p:]
        values = {}
        for prm in self.params:
            name, idx = prm.name.rstrip("]").split("[")
            values[prm] = float((gammas if name == "gamma" else betas)[int(idx)])
        bound = self.circuit.assign_parameters(values)
        return Statevector(bound)

    def probs(self, params):
        return self.statevector(params).probabilities()

    def expectation(self, params):
        if self.hamiltonian is None:
            self.hamiltonian = cost_hamiltonian(self.w)
        return float(np.real(self.statevector(params).expectation_value(self.hamiltonian)))
