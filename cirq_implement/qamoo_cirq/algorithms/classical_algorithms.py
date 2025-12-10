import os
import sys
import numpy as np
import json
import networkx as nx
from collections.abc import Sequence
from tqdm import tqdm
from time import time

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from qamoo_cirq.utils.data_structures import ProblemGraphBuilder
from qamoo_cirq.utils.graphs import linearize_graphs
from qamoo_cirq.utils.utils import save_results, write_runtime

import gurobipy as gp
from gurobipy import GRB
from gurobipy import tupledict, Var

import cirq


def random(config, overwrite_results=False):
    t1 = time()

    problem = config.problem
    objective_graphs = problem.objective_graphs
    num_qubits = len(objective_graphs[0].nodes)

    try:
        os.makedirs(config.results_folder)
    except FileExistsError:
        if overwrite_results:
            print("Folder exists!")
        else:
            raise FileExistsError()

    t2 = time()

    samples = np.random.randint(low=0, high=2, size=(config.num_samples, num_qubits), dtype='b')

    t3 = time()
    save_results(config.results_folder, samples, None)
    write_runtime(config.results_folder, t2 - t1, t3 - t2)


def _graph2f(graph: nx.Graph, x: tupledict[int, Var]) -> gp.QuadExpr:
    return sum(x[u] * (1 - x[v]) * data['weight'] + x[v] * (1 - x[u]) * data['weight']
               for u, v, data in graph.edges(data=True))


def _gurobi_objective_function(graphs: list[nx.Graph],
                              x: tupledict[int, Var], c_values: list[float]) -> gp.QuadExpr:
    assert len(graphs) == len(c_values)
    graph = linearize_graphs(graphs, c_values)
    return _graph2f(graph, x)


def _get_gurobi_samples(linearizations: list[list[float]],
                       problem_graphs: list[nx.Graph]) -> np.ndarray:
    samples = []
    for lin_vec in tqdm(linearizations):
        model = gp.Model('MaxCut')
        model.Params.LogToConsole = 0
        model.params.Threads = 1
        x = model.addVars(len(problem_graphs[0].nodes), vtype=GRB.BINARY, name='x')
        f = _gurobi_objective_function(problem_graphs, x, lin_vec)
        model.setObjective(f, sense=GRB.MAXIMIZE)
        model.optimize()
        solution = [int(x[i].X) for i in range(len(problem_graphs[0].nodes))]
        samples.append(solution)
    return np.array(samples, dtype='b')


def weighted_sum(config, overwrite_results=False):
    t1 = time()

    problem = config.problem
    objective_graphs = problem.objective_graphs

    try:
        os.makedirs(config.results_folder)
    except FileExistsError:
        if overwrite_results:
            print("Folder exists!")
        else:
            raise FileExistsError()

    objective_weights = config.objective_weights
    t2 = time()

    samples = _get_gurobi_samples(objective_weights, objective_graphs)

    t3 = time()
    save_results(config.results_folder, samples, objective_weights)
    write_runtime(config.results_folder, t2 - t1, t3 - t2)


import numpy as np
import cvxpy as cp
import networkx as nx
from tqdm import tqdm

def _solve_sdp_maxcut(graph: nx.Graph) -> np.ndarray:
    """
    Solve the MaxCut SDP relaxation for a graph.
    Returns the Gram matrix X (symmetric PSD) for random hyperplane rounding.
    """
    n = len(graph.nodes)
    W = nx.to_numpy_array(graph, weight='weight')  # adjacency matrix

    # SDP variable: X in R^{n x n}, symmetric PSD
    X = cp.Variable((n, n), PSD=True)

    # Objective: maximize (1/4) sum_{i,j} w_ij * (1 - X_ij)
    objective = cp.Maximize(0.25 * cp.sum(cp.multiply(W, (1 - X))))

    # Constraints: diagonal = 1
    constraints = [cp.diag(X) == 1]

    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.SCS, verbose=False)  # can also use 'CVXOPT', 'MOSEK', etc.

    return X.value

##RE-IMPLEMENTING GOEMANS WILLIAMNSON USING CIRQ BC IT DOESN'T COME W THE PACKAGE
def _random_hyperplane_rounding(X: np.ndarray, num_samples: int = 100) -> np.ndarray:
    """
    Perform the random hyperplane rounding on SDP solution X.
    Returns binary samples of shape (num_samples, n).
    """
    n = X.shape[0]
    # Cholesky or eigen-decomposition for Gram factorization
    eigvals, eigvecs = np.linalg.eigh(X)
    # ensure non-negative eigenvalues
    eigvals[eigvals < 0] = 0
    L = eigvecs @ np.diag(np.sqrt(eigvals))
    
    samples = []
    for _ in range(num_samples):
        r = np.random.randn(n)  # random hyperplane
        y = L @ r
        sample = (y >= 0).astype(int)
        samples.append(sample)
    return np.array(samples, dtype='b')


def _get_gwo_samples(num_cuts: int, c_values: np.ndarray, problem_graphs: list[nx.Graph]) -> np.ndarray:
    """
    Mimics Qiskit Goemans-Williamson optimizer behavior:
    - Solve SDP for each linearized MaxCut graph
    - Apply random hyperplane rounding num_cuts times
    """
    gwo_samples = []
    for c_vector in tqdm(c_values):
        # linearize graphs using the weight vector
        linearized_graph = linearize_graphs(problem_graphs, c_vector)
        X = _solve_sdp_maxcut(linearized_graph)
        samples = _random_hyperplane_rounding(X, num_samples=num_cuts)
        gwo_samples.append(samples)
    return np.array(gwo_samples, dtype='b')


def goemans_williamson(config, overwrite_results=False):
    """
    Solve multi-objective MaxCut using SDP + random hyperplane rounding
    (identical to Qiskit's GoemansWilliamsonOptimizer)
    """
    from time import time
    t1 = time()

    problem = config.problem
    objective_graphs = problem.objective_graphs

    try:
        os.makedirs(config.results_folder)
    except FileExistsError:
        if overwrite_results:
            print('Folder exists!')
        else:
            raise FileExistsError()

    objective_weights = config.objective_weights
    t2 = time()

    gwo_samples = _get_gwo_samples(config.shots, objective_weights, objective_graphs)
    
    # flatten into 2D samples array
    samples = []
    for i in range(gwo_samples.shape[0]):
        samples += list(gwo_samples[i, :, :])
    samples = np.array([[int(x) for x in sample] for sample in list(samples)], dtype='b')

    t3 = time()

    # save results (same as Qiskit version)
    save_results(config.results_folder, samples, objective_weights)
    write_runtime(config.results_folder, t2-t1, t3-t2)


def _mo_maxcut_milp_gurobi(graphs, c, lb):
    model = gp.Model("mo_maxcut")
    model.Params.LogToConsole = 0
    model.params.Threads = 1

    x = [model.addVar(vtype=GRB.BINARY, name=f"x_{i}") for i in range(len(graphs[0].nodes))]
    e = {(i, j): model.addVar(vtype=GRB.BINARY, name=f"e_{i}_{j}") for (i, j) in graphs[0].edges}

    for edge in graphs[0].edges:
        model.addConstr(e[edge] <= x[edge[0]] + x[edge[1]])
        model.addConstr(e[edge] <= 2 - x[edge[0]] - x[edge[1]])
        model.addConstr(e[edge] >= x[edge[0]] - x[edge[1]])
        model.addConstr(e[edge] >= x[edge[1]] - x[edge[0]])

    objectives = []
    for k, graph in enumerate(graphs):
        objectives += [sum([e[edge[:2]] * edge[2]["weight"] for edge in graph.edges(data=True)])]
        model.addConstr(objectives[k] >= lb[k])

    weighted_objective = sum([c[k] * objectives[k] for k in range(len(graphs))])
    model.setObjective(weighted_objective, GRB.MAXIMIZE)

    model.optimize()

    if model.Status == GRB.OPTIMAL:
        return [x_.X for x_ in x]
    elif model.Status == GRB.INFEASIBLE:
        return None
    else:
        raise ValueError(f"Unexpected GUROBI model status: {model.Status}")


def random_eps_constraint(config, overwrite_results=False):
    t1 = time()

    objective_graphs = config.problem.objective_graphs
    results_folder = config.results_folder

    try:
        os.makedirs(results_folder)
    except FileExistsError:
        if overwrite_results:
            print("Folder exists!")
        else:
            raise FileExistsError()

    objective_weights = config.objective_weights
    lower_bounds = config.problem.lower_bounds
    upper_bounds = config.problem.upper_bounds
    np.random.seed(config.eps_seed)
    eps_samples = np.random.rand(config.total_num_samples, config.problem.num_objectives)
    eps_samples = (upper_bounds - lower_bounds) * eps_samples + lower_bounds

    t2 = time()
    samples = []
    num_infeasible = 0
    for i in tqdm(range(config.total_num_samples)):
        eps_sample = eps_samples[i]
        j = i // config.shots
        c = objective_weights[j]
        sample = _mo_maxcut_milp_gurobi(objective_graphs, c, eps_sample)
        if sample is None:
            num_infeasible += 1
            if len(samples) > 0:
                sample = samples[-1]
            else:
                sample = _mo_maxcut_milp_gurobi(objective_graphs, c, lower_bounds)
        samples += [sample]

    samples = np.array(samples, dtype='b')

    t3 = time()
    save_results(results_folder, samples, objective_weights)
    write_runtime(config.results_folder, t2 - t1, t3 - t2)

    np.save(results_folder + "eps_samples.npy", eps_samples)
    with open(results_folder + "hv_estimate.json", "w") as f:
        feasible_fraction = 1 - num_infeasible / len(samples)
        v_bounds = np.prod(upper_bounds - lower_bounds)
        hv_estimate = {
            "feasible_fraction": feasible_fraction,
            "v_bounds": v_bounds,
            "hv_estimate": v_bounds * feasible_fraction,
            "num_eps_samples": len(samples),
        }
        json.dump(hv_estimate, f)
