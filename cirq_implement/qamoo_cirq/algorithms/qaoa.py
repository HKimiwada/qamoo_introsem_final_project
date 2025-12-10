import sys 
import os
import json
import numpy as np
from collections import OrderedDict
from tqdm import tqdm
import time
import sympy
import cirq
import qsimcirq

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root) 

from qamoo_cirq.configs.configs import QAOAConfig
from qamoo_cirq.utils.data_structures import ProblemGraphBuilder

from qamoo_cirq.utils.graphs import linearize_graphs
from qamoo_cirq.utils.transpilation import get_coeff_dict_from_ising

def prepare_qaoa_circuits(config, overwrite_results=True):
    """
    Prepare a Cirq QAOA circuit with per-sample parameter dictionaries.
    """
    problem = config.problem
    p = config.p
    objective_weights = config.objective_weights

    os.makedirs(config.results_folder, exist_ok=True)
    if overwrite_results:
        print(f"Using existing folder: {config.results_folder}")

    # Load and linearize graphs
    objective_graphs = [
        ProblemGraphBuilder.deserialize(os.path.join(problem.problem_folder, f'problem_graph_{idx}.json'))
        for idx in range(problem.num_objectives)
    ]
    linearized_graphs = [linearize_graphs(objective_graphs, w) for w in objective_weights]

    # Get Ising coefficients
    coeff_dicts = [get_coeff_dict_from_ising(g) for g in linearized_graphs]

    # Qubits
    n_qubits = max(len(g.nodes) for g in linearized_graphs)
    qubits = cirq.LineQubit.range(n_qubits)

    # Symbolic parameters
    beta_symbols = [sympy.Symbol(f'beta_{i}') for i in range(p)]
    theta_symbols = []
    for coeff_dict in coeff_dicts:
        theta_symbols += [sympy.Symbol(f'theta_{i}') for i in range(len(coeff_dict))]
    theta_idx = 0

    # Build circuit
    circuit = cirq.Circuit()
    circuit.append([cirq.H(q) for q in qubits])  # initial Hadamard

    # Create per-sample parameter dictionaries
    parameter_dicts = [{} for _ in range(config.num_samples)]

    # QAOA layers
    for layer in range(p):
        gamma_l = config.optimal_parameters[layer]
        beta_l  = config.optimal_parameters[layer]  # mixer parameter

        # Problem unitary (ZZ gates)
        for g_idx, coeff_dict in enumerate(coeff_dicts):
            weight = objective_weights[g_idx]
            weight = np.mean(weight)
            for (i,j), coeff in coeff_dict.items():
                theta = sympy.Symbol(f'theta_{theta_idx}')
                theta_idx += 1
                circuit.append(cirq.ZZ(qubits[i], qubits[j]) ** (theta / np.pi))
                # assign per-sample numeric values
                for sample_idx in range(config.num_samples):
                    parameter_dicts[sample_idx][str(theta)] = gamma_l * coeff * weight

        # Mixer unitary (RX gates)
        for q in qubits:
            for sample_idx in range(config.num_samples):
                parameter_dicts[sample_idx][str(beta_symbols[layer])] = 2 * beta_l
            circuit.append(cirq.rx(beta_symbols[layer]*2)(q))

    # Measurement
    circuit.append([cirq.measure(q, key=f'm_{i}') for i, q in enumerate(qubits)])

    # Save circuit and parameter dictionaries
    with open(os.path.join(config.results_folder, 'parameterized_circuit.json'), 'w') as f:
        f.write(cirq.to_json(circuit))
    with open(os.path.join(config.results_folder, 'parameter_dicts.json'), 'w') as f:
        json.dump(parameter_dicts, f)

    print(f"Prepared circuit for {n_qubits} qubits with {p} layers.")
    print(f"Circuit and parameters saved in {config.results_folder}")


def batch_execute_qaoa_circuits_parametrized(configs, debug=False):
    """
    Execute Cirq QAOA circuits with per-sample parameter dictionaries.
    """
    simulator = cirq.Simulator()

    for config in configs:
        if debug:
            print(f"\n=== Processing config: {getattr(config, 'run_id', 'unknown')} ===")

        # Load circuit
        circuit_path = os.path.join(config.results_folder, 'parameterized_circuit.json')
        with open(circuit_path, 'r') as f:
            circuit = cirq.read_json(f)

        # Load parameter dictionaries
        param_dicts_path = os.path.join(config.results_folder, 'parameter_dicts.json')
        with open(param_dicts_path, 'r') as f:
            parameter_dicts = json.load(f)

        # Collect all symbols in the circuit
        circuit_symbols = set()
        for op in circuit.all_operations():
            for attr in ['exponent', 'phase_exponent', 'half_turns']:
                val = getattr(op.gate, attr, None)
                if hasattr(val, 'free_symbols'):
                    circuit_symbols.update(val.free_symbols)
        if debug:
            print(f"Symbols found: {[str(s) for s in circuit_symbols]}")

        all_samples = []

        # Run each parameter set
        for idx, param_set in enumerate(tqdm(parameter_dicts)):
            # resolver_dict = {}
            # for sym in circuit_symbols:
            #     # safely map each symbol to numeric value
            #     resolver_dict[str(sym)] = float(param_set.get(str(sym), 0.0))
            # resolver = cirq.ParamResolver(resolver_dict)
            resolver_dict = {str(sym): float(param_set[str(sym)]) for sym in circuit_symbols}
            resolver = cirq.ParamResolver(resolver_dict)
            result = simulator.run(circuit, param_resolver=resolver, repetitions=config.shots)
            num_nodes = len(circuit.all_qubits())
            num_shots = config.shots
            # Collect samples in array
            # full_bits_array = np.zeros((num_shots, num_nodes), dtype=np.int8)
            # for key, bits_array in result.measurements.items():
            #     for shot_idx in range(num_shots):
            #         full_bits_array[shot_idx, :bits_array.shape[1]] = bits_array[shot_idx, ::-1]
            qubits_list = sorted(circuit.all_qubits())
            num_qubits = len(qubits_list)
            full_bits_array = np.zeros((num_shots, num_qubits), dtype=np.int8)

            for key, bits_array in result.measurements.items():
                qubit_index = int(key.split('_')[1])  # assumes keys like 'm_0', 'm_1'
                full_bits_array[:, qubit_index] = bits_array[:, 0]

            all_samples += full_bits_array.tolist()
            print(full_bits_array.tolist())
            #all_samples += full_bits_array.tolist()

        all_samples = np.array(all_samples, dtype=np.int8)
        np.save(os.path.join(config.results_folder, 'samples.npy'), all_samples)
        if debug:
            print(f"Saved {len(all_samples)} samples for config {getattr(config, 'run_id', 'unknown')}")

def get_initial_layout(config: QAOAConfig, backend=None):
    """Cirq does not need hardware layout mapping for simulator; stub."""
    print("Cirq simulator: get_initial_layout skipped.")
    config.initial_layout = None


def session_execute_qaoa_circuits_parametrized(configs, backend=None):
    """Stub for Cirq: Use batch_execute instead."""
    print("Cirq simulator: session_execute_qaoa_circuits_parametrized redirected to batch_execute.")
    batch_execute_qaoa_circuits_parametrized(configs, backend=backend)


def load_hardware_results(configs, backend=None):
    """Stub for Cirq: hardware jobs not supported."""
    print("Cirq simulator: load_hardware_results skipped.")


def remove_idle_qwires(qc):
    """Cirq automatically ignores idle qubits; return original."""
    return qc