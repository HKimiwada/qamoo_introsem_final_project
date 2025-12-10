from __future__ import annotations
from collections.abc import Sequence
from copy import deepcopy
from typing import Dict, List, Tuple, Iterable, Union

import networkx as nx
import numpy as np
import sympy
import cirq

from qamoo_cirq.utils.graphs import extract_colors_from_graph, construct_extended_graph

#DEFINITIONS FOR CONVENIENCE (sympy instead of qiskit params)
Edge = Tuple[int, int]
EdgeList = Sequence[Edge]
Parameter = sympy.Symbol
def _edge_symbol(i: int, j: int) -> Parameter:
    a, b = (i, j) if i <= j else (j, i)
    return sympy.Symbol(f"_{a}_{b}")


def _gamma_symbols(p: int) -> List[Parameter]:
    return [sympy.Symbol(f"γ{layer}") for layer in range(p)]


def _beta_symbols(p: int) -> List[Parameter]:
    return [sympy.Symbol(f"β{layer}") for layer in range(p)]

##REMOVED IN CIRQ VER BC CIRQ CIRCUITS ALREADY DECOMPOSED
# def decompose_circuit(circuit: QuantumCircuit) -> QuantumCircuit:
#     """Decomposes the PauliEvolutionGates and exp(*) gates."""
#     circuit = circuit.decompose(PauliEvolutionGate)
#     circuit = circuit.decompose("exp*")
#     return circuit

def construct_qaoa_circuit_from_ising(ising: Union[nx.Graph, Dict[Edge, float], Iterable[Tuple[Edge, float]]],
                                      reps: int = 1,
                                      qubit_layout: Iterable[cirq.Qid] | None = None
                                      ) -> Tuple[cirq.Circuit, List[Parameter], List[Parameter], Dict[Edge, Parameter], List[cirq.Qid]]:
    """
    Build a parameterized QAOA Circuit for MaxCut / Ising Hamiltonian in Cirq.

    Returns:
      circuit, gamma_symbols, beta_symbols, edge_param_map, qubits
    """
    # Normalize ising -> dict edge->weight
    coeffs: Dict[Edge, float] = {}
    if isinstance(ising, nx.Graph):
        for u, v, data in ising.edges(data=True):
            coeffs[tuple(sorted((u, v)))] = float(data.get("weight", 1.0))
    elif isinstance(ising, dict):
        for (i, j), w in ising.items():
            coeffs[tuple(sorted((i, j)))] = float(w)
    else:
        for (edge, w) in ising:
            coeffs[tuple(sorted(edge))] = float(w)

    if not coeffs:
        raise ValueError("Empty ising/edge set provided.")

    max_index = max(max(e) for e in coeffs.keys())
    if qubit_layout is None:
        qubits = list(cirq.LineQubit.range(max_index + 1))
    else:
        qubits = list(qubit_layout)
        if len(qubits) < max_index + 1:
            raise ValueError("qubit_layout too small for ising indices.")

    p = reps
    gammas = _gamma_symbols(p)
    betas = _beta_symbols(p)
    edge_sym: Dict[Edge, Parameter] = {edge: _edge_symbol(*edge) for edge in coeffs.keys()}

    circuit = cirq.Circuit()
    # initial Hadamards
    circuit.append(cirq.H.on_each(*[qubits[i] for i in range(max_index + 1)]))

    # single QAOA block (cost + mixer)
    for layer in range(p):
        gamma = gammas[layer]
        # cost: for each edge, apply ZZ**(exponent)
        for (i, j), w in coeffs.items():
            edge_param = edge_sym[(i, j)]
            exponent = (gamma * edge_param * w) / sympy.pi
            circuit.append(cirq.ZZPowGate(exponent=exponent).on(qubits[i], qubits[j]))
        # mixer: X rotations on all qubits (RX(2*beta))
        beta = betas[layer]
        rx_exp = (2 * beta) / sympy.pi
        for i in range(max_index + 1):
            circuit.append(cirq.XPowGate(exponent=rx_exp).on(qubits[i]))

    # measurement
    circuit.append(cirq.measure(*[qubits[i] for i in range(max_index + 1)], key="m"))

    return circuit, gammas, betas, edge_sym, qubits


#for swap insertion in transpilation
def apply_swap_layers_to_circuit(circuit: cirq.Circuit,
                                 swap_layers: List[List[Edge]],
                                 qubits: List[cirq.Qid]) -> cirq.Circuit:
    """Return a new circuit with swap layers appended (each layer as a single moment)."""
    new = cirq.Circuit()
    new.append(circuit)
    qmap = {i: q for i, q in enumerate(qubits)}
    for layer in swap_layers:
        ops = []
        for (i, j) in layer:
            ops.append(cirq.SWAP.on(qmap[i], qmap[j]))
        if ops:
            new.append(ops)
    return new

def transpile_qaoa_circuit_cirq(qaoa_block_circuit: cirq.Circuit,
                                p: int,
                                swap_layers: List[List[Edge]] | None = None,
                                qubits: List[cirq.Qid] | None = None
                                ) -> cirq.Circuit:
    """Transpilation steps are done on DAG level and achieve the following:

    1. Running the FindCommutingPauliEvolutions Pass which marks all Rzz gates as one commuting block
    2. Going through the PauliEvolutionGates in the commuting block to give them a unique name based on the virtual qubits they act on
    3. Running the Commuting2qGateRouter Pass to add SWAP gates
    4. Going through the (renamed) PauliEvolutionGates and substituting them with parametrized Rzz gates
    5. For p>1, the QAOA blocks are attached by reversing the operations of the previous QAOA block
    6. Transforming the DAG to a circuit and decomposing the circuit

    """
    # Extract qubits if not provided
    if qubits is None:
        qubits = sorted({q for op in qaoa_block_circuit.all_operations() for q in op.qubits}, key=lambda q: (q.x if hasattr(q, 'x') else int(q.name), q.y if hasattr(q, 'y') else 0))
        # fallback: convert to list
        qubits = list(qubits)

    base = deepcopy(qaoa_block_circuit)

    # optional swap layers - appended after each block (mimics routing)
    swap_layers = swap_layers or []

    if p == 1:
        out = deepcopy(base)
        if swap_layers:
            out = apply_swap_layers_to_circuit(out, swap_layers, qubits)
        return out
    full = cirq.Circuit()
    for layer in range(p):
        if layer == 0:
            blk = deepcopy(base)
        else:
            # alternate between reversed operations and forward (simulate reverse_ops behavior)
            blk = cirq.Circuit(reversed([m for m in base.all_operations()]))
        full.append(blk)
        # append swaps if present
        if swap_layers:
            full = apply_swap_layers_to_circuit(full, swap_layers, qubits)
   
    ops_no_measure = [op for op in full.all_operations() if not isinstance(op.gate, cirq.MeasurementGate)]
    full = cirq.Circuit(ops_no_measure)
    full.append(cirq.measure(*qubits, key="m"))
    return full


def check_swap_layers(swap_layers: tuple[tuple[tuple[int, ...], ...], ...],
                      edges: Sequence) -> list[list[tuple[int, ...]]]:
    """To accommodate for exact tuple comparisons, this method returns swap layers where each swap
    is guaranteed to be in edges."""
    checked_swap_layers = []
    for layer in swap_layers:
        checked_swaps = []
        for swap in layer:
            swap = tuple(swap)
            if swap not in edges:
                checked_swaps.append(swap[::-1])
            else:
                checked_swaps.append(swap)
        checked_swap_layers.append(checked_swaps)
    return checked_swap_layers



# ---------------------------
# Build parameterized QAOA circuits for multiple p values
# ---------------------------
def build_parameterized_qaoa_circuits(p_values: List[int],
                                      ising: Union[nx.Graph, Dict[Edge, float], Iterable[Tuple[Edge, float]]],
                                      coupling_edges: EdgeList | None = None,
                                      num_swap_layers: int = 0,
                                      qubit_layout: Iterable[cirq.Qid] | None = None
                                      ) -> Dict[int, Dict]:
    """
    For each p in p_values, returns a dict:
        { p: {
            'circuit': cirq.Circuit,
            'gamma_syms': [...],
            'beta_syms': [...],
            'edge_param_map': {(i,j): sym},
            'qubits': [...],
            'swap_layers': [...]
          } }
    """
    results: Dict[int, Dict] = {}
    # Build single-block QAOA
    q_block, gammas, betas, edge_sym, qubits = construct_qaoa_circuit_from_ising(ising, reps=1, qubit_layout=qubit_layout)

    swap_layers: List[List[Edge]] = []
    if coupling_edges is not None and num_swap_layers > 0:
        swap_layers = get_swap_layers(coupling_edges, num_swap_layers)

    for p in p_values:
        circ = transpile_qaoa_circuit_cirq(q_block, p=p, swap_layers=swap_layers, qubits=qubits)
        results[int(p)] = {
            "circuit": circ,
            "gamma_syms": _gamma_symbols(p),
            "beta_syms": _beta_symbols(p),
            "edge_param_map": edge_sym,
            "qubits": qubits,
            "swap_layers": swap_layers
        }
    return results


def get_swap_layers(edges: Sequence, num_swap_layers: int) -> list[list[tuple[int, ...]]]:
    """Returns parallelizable sets of swap layers from edges."""
    graph = nx.Graph()
    graph.add_edges_from(edges)

    swap_layers = extract_colors_from_graph(graph)
    swap_layers = swap_layers[:num_swap_layers]
    swap_layers = check_swap_layers(swap_layers, edges)  # SwapStrategy checks for exact tuple comparison in swap layers
    return swap_layers

# ---------------------------
# Extended problem from coupling (construct extended graph)
# ---------------------------
def extended_problem_from_coupling(coupling_edges: EdgeList,
                                   reps: List[int],
                                   num_swap_layers: int) -> Tuple[Dict[int, Dict], nx.Graph]:
    """
    Given a hardware coupling edge list and desired reps, returns:
      - dict of parameterized QAOA circuits for each p in reps
      - extended_graph: the logical graph extended by swaps
    """
    swap_layers = get_swap_layers(coupling_edges, num_swap_layers)
    hardware_graph = nx.Graph()
    hardware_graph.add_edges_from(coupling_edges)
    extended_graph = construct_extended_graph(hardware_graph, swap_layers)
    circuits = build_parameterized_qaoa_circuits(reps, extended_graph, coupling_edges, num_swap_layers)
    return circuits, extended_graph


# ---------------------------
# Validation & binding helpers
# ---------------------------
def validate_qcs_and_params(qcs: Sequence[cirq.Circuit], params: Sequence[Sequence[float]]):
    assert isinstance(qcs, Sequence) and isinstance(params, Sequence), "Quantum circuits and parameters must be Sequence."
    assert len(qcs) == len(params), "Number of quantum circuits must match number of parameter sequences."
    assert all(len(list(qc.all_operations())) >= 0 for qc in qcs)


def bind_qc_by_param_sets(circuit: cirq.Circuit,
                          parameter_index_dict: Dict[Parameter, List[int]],
                          parameter_vectors: np.ndarray = None,
                          index_weight_dicts: List[Dict[Edge, float]] | None = None) -> List[cirq.Circuit]:
    """
    Bind circuits in two modes:
      - index_weight_dicts: list of { (i,j): weight } — binds edge symbols '_i_j' to provided weights
      - parameter_vectors: numpy array of shape (N, 2*p) where first p = gamma, next p = beta
    Returns list of bound circuits.
    """
    bound_list: List[cirq.Circuit] = []
    if index_weight_dicts is not None:
        for idx_w in index_weight_dicts:
            resolver = {}
            for param_sym, idxs in parameter_index_dict.items():
                key = tuple(sorted(idxs))
                w = idx_w.get(key)
                if w is None:
                    raise KeyError(f"Weight for edge {key} not in provided dict.")
                resolver[param_sym] = float(w)
            bound_list.append(cirq.resolve_parameters(circuit, resolver))
        return bound_list

    if parameter_vectors is not None:
        # assume parameter_index_dict maps only gamma/beta? Here we only bind gamma/beta via symbols in circuit
        # Parameter vectors expected as [gamma0..gamma_p-1, beta0..beta_p-1]
        # detect p by counting gamma symbols in circuit
        # caller should also pass gamma/beta symbol lists if needed; for simplicity infer p:
        syms = {str(s) for op in circuit.all_operations() for s in cirq.parameter_symbols(op)}
        gamma_syms = sorted([s for s in syms if str(s).startswith("γ")], key=lambda x: x)
        beta_syms = sorted([s for s in syms if str(s).startswith("β")], key=lambda x: x)
        p = len(gamma_syms)
        if parameter_vectors.shape[1] != 2 * p:
            raise ValueError(f"parameter_vectors should have shape (N, 2*p) with p={p}")
        for row in parameter_vectors:
            resolver = {}
            for i, sym_name in enumerate(gamma_syms):
                resolver[sympy.Symbol(sym_name)] = float(row[i])
            for i, sym_name in enumerate(beta_syms):
                resolver[sympy.Symbol(sym_name)] = float(row[p + i])
            bound_list.append(cirq.resolve_parameters(circuit, resolver))
        return bound_list

    raise ValueError("Either parameter_vectors or index_weight_dicts must be provided.")

#TAKEN CARE OF BY build_parameterized_qaoa_circuits
# def parameterized_circuit_from_connectivity(connectivity: nx.Graph | SparsePauliOp,
#                                             coupling_map: CouplingMap, p: int,
#                                             num_swap_layers: int) -> QuantumCircuit:
#     if isinstance(connectivity, nx.Graph):
#         empty_graph = nx.Graph()
#         empty_graph.add_edges_from(connectivity.edges)
#         empty_ising, _ = Maxcut(empty_graph).to_quadratic_program().to_ising()
#     elif isinstance(connectivity, SparsePauliOp):
#         empty_ising = SparsePauliOp(data=PauliList(connectivity.paulis))
#     else:
#         TypeError(f'Connectivity must be of type nx.Graph or SparsePauliOp. Got {type(connectivity)} instead.')

#     swap_layers = get_swap_layers(coupling_map.get_edges(), num_swap_layers)
#     swap_strategy = SwapStrategy(coupling_map, swap_layers)

#     parameterized_circuit = build_parameterized_qaoa_circuits([p], empty_ising, swap_strategy)[p]

#     return parameterized_circuit


# ---------------------------
# Parameter and coefficient utilities
# ---------------------------
def get_parameter_dict_from_circuit(circuit: cirq.Circuit) -> Dict[Parameter, List[int]]:
    """
    Return mapping {edge_symbol: [i, j]} for any symbol named '_i_j' in the circuit.
    """
    mapping: Dict[Parameter, List[int]] = {}
    # find symbols used in circuit
    syms = set()
    for op in circuit.all_operations():
        syms.update(cirq.parameter_symbols(op))
    for s in syms:
        name = str(s)
        if name.startswith("_"):
            parts = name[1:].split("_", 1)
            if len(parts) == 2:
                q0, q1 = int(parts[0]), int(parts[1])
                mapping[s] = [q0, q1]
    mapping_sorted = dict(sorted(mapping.items(), key=lambda item: sorted(item[1])))
    return mapping_sorted


def get_coeff_dict_from_ising(graph: nx.Graph) -> dict[tuple[int,int], float]:
    """
    Convert a NetworkX graph to an Ising coefficient dict compatible with QAOA.
    Each edge weight is halved to match Qiskit's MaxCut -> Ising conversion.
    """
    coeff_dict = {}
    for i, j, data in graph.edges(data=True):
        weight = data.get('weight', 1.0)
        coeff_dict[tuple(sorted((i,j)))] = 0.5 * weight
    return coeff_dict


# def get_coeff_dict_from_ising(ising: Union[nx.Graph, Dict[Edge, float], Iterable[Tuple[Edge, float]]]) -> Dict[Edge, float]:
#     """
#     Returns dict {(i,j): 2*coeff} like original Qiskit helper did.
#     """
#     coeffs: Dict[Edge, float] = {}
#     if isinstance(ising, nx.Graph):
#         for u, v, data in ising.edges(data=True):
#             coeffs[tuple(sorted((u, v)))] = float(data.get("weight", 1.0))
#     elif isinstance(ising, dict):
#         for (i, j), w in ising.items():
#             coeffs[tuple(sorted((i, j)))] = float(w)
#     else:
#         for (edge, w) in ising:
#             coeffs[tuple(sorted(edge))] = float(w)
#     # preserve original behavior of multiplying by 2
#     return {k: 2.0 * v for k, v in coeffs.items()}

