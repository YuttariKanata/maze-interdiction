from __future__ import annotations
from dataclasses import dataclass
from math import inf, isfinite
from time import perf_counter
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from .core import Coord, Instance, shortest_path
from .milp import SolveResult

@dataclass(frozen=True, slots=True)
class _MasterResult:
    status: str
    blocks: tuple[Coord, ...] | None
    target_distance: int | None
    distance_upper_bound: float | None
    message: str
    explored_nodes: int | None

def solve_pathcut(instance: Instance, *, time_limit: float | None=60.0, display: bool=False) -> SolveResult:
    """Solve by branch-and-cut over short s-t paths.

    The restricted master maximizes an integer lower estimate D of the shortest
    path. For every discovered path P, it adds

        D <= length(P) + M * sum(x[v] for v in P eligible for blocking).

    If the current board has a shortest path shorter than D, that path violates
    one missing cut and is added. If no violated shortest-path cut remains and
    the restricted master is solved to optimality, the solution is globally
    optimal for the full (exponentially many constraints) model.
    """
    if time_limit is not None and time_limit <= 0:
        raise ValueError('time_limit must be positive or None')
    started = perf_counter()
    nodes = tuple(((r, c) for r in range(instance.rows) for c in range(instance.cols) if (r, c) not in instance.fixed_blocks))
    candidates = instance.available_cells
    if instance.blocks_to_add > len(candidates):
        raise ValueError('not enough cells available for added blocks')
    cuts: dict[tuple[Coord, ...], int] = {}
    best_blocks: tuple[Coord, ...] = ()
    best_path: tuple[Coord, ...] = ()
    best_distance: int | None = None
    best_bound: float | None = float(len(nodes) - 1)
    total_nodes = 0
    last_message = ''
    while True:
        if time_limit is not None:
            remaining = time_limit - (perf_counter() - started)
            if remaining <= 0:
                break
        else:
            remaining = None
        master = _solve_master(instance, cuts=cuts, time_limit=remaining, display=display)
        last_message = master.message
        if master.explored_nodes is not None:
            total_nodes += master.explored_nodes
        if master.distance_upper_bound is not None:
            best_bound = master.distance_upper_bound
        if master.blocks is None or master.target_distance is None:
            if master.status == 'infeasible' and best_distance is None:
                return SolveResult(blocks=(), distance=None, path=(), status='infeasible', optimal=False, message=master.message, solve_time=perf_counter() - started, mip_gap=None, distance_upper_bound=None, explored_nodes=total_nodes, method='path-cut-milp', cuts_added=len(cuts))
            if master.status == 'infeasible':
                raise RuntimeError('path-cut master became infeasible after finding a feasible incumbent')
            break
        current = shortest_path(instance, master.blocks)
        if not current.reachable or current.distance is None:
            raise RuntimeError('path-cut master returned a disconnected board')
        if best_distance is None or current.distance > best_distance:
            best_blocks = master.blocks
            best_path = current.path
            best_distance = current.distance
        if master.target_distance <= current.distance:
            optimal = master.status == 'optimal'
            return SolveResult(blocks=tuple(sorted(best_blocks)), distance=best_distance, path=best_path, status='optimal' if optimal else 'limit', optimal=optimal, message=master.message, solve_time=perf_counter() - started, mip_gap=None, distance_upper_bound=float(best_distance) if optimal else best_bound, explored_nodes=total_nodes, method='path-cut-milp', cuts_added=len(cuts))
        path = current.path
        key = tuple(path)
        if key in cuts:
            raise RuntimeError('duplicate violated path cut; master model is inconsistent')
        cuts[key] = current.distance
        if master.status == 'limit' and time_limit is not None:
            break
    if best_distance is None:
        return SolveResult(blocks=(), distance=None, path=(), status='limit', optimal=False, message=last_message or 'time limit reached before a feasible incumbent was found', solve_time=perf_counter() - started, mip_gap=None, distance_upper_bound=best_bound, explored_nodes=total_nodes, method='path-cut-milp', cuts_added=len(cuts))
    if best_bound is None or best_bound < best_distance:
        best_bound = float(best_distance)
    return SolveResult(blocks=tuple(sorted(best_blocks)), distance=best_distance, path=best_path, status='limit', optimal=False, message=last_message or 'overall time limit reached', solve_time=perf_counter() - started, mip_gap=None, distance_upper_bound=best_bound, explored_nodes=total_nodes, method='path-cut-milp', cuts_added=len(cuts))

def _solve_master(instance: Instance, *, cuts: dict[tuple[Coord, ...], int], time_limit: float | None, display: bool) -> _MasterResult:
    nodes = tuple(((r, c) for r in range(instance.rows) for c in range(instance.cols) if (r, c) not in instance.fixed_blocks))
    node_set = set(nodes)
    candidates = instance.available_cells
    x_id = {cell: i for i, cell in enumerate(candidates)}
    q = len(candidates)
    arcs: list[tuple[Coord, Coord]] = []
    for u in nodes:
        r, c = u
        for v in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if v in node_set:
                arcs.append((u, v))
    n = len(nodes)
    a = len(arcs)
    distance_var = q
    flow_offset = q + 1
    nvars = q + 1 + a
    objective = np.zeros(nvars, dtype=float)
    objective[distance_var] = -1.0
    lower = np.zeros(nvars, dtype=float)
    upper = np.ones(nvars, dtype=float)
    upper[distance_var] = float(n - 1)
    integrality = np.zeros(nvars, dtype=np.uint8)
    integrality[:q] = 1
    integrality[distance_var] = 1
    row_indices: list[int] = []
    col_indices: list[int] = []
    coefficients: list[float] = []
    row_lower: list[float] = []
    row_upper: list[float] = []

    def add_row(terms: dict[int, float], lb: float=-inf, ub: float=inf) -> None:
        row = len(row_lower)
        for col, value in terms.items():
            if value:
                row_indices.append(row)
                col_indices.append(col)
                coefficients.append(value)
        row_lower.append(lb)
        row_upper.append(ub)
    add_row({j: 1.0 for j in range(q)}, lb=float(instance.blocks_to_add), ub=float(instance.blocks_to_add))
    big_m = float(n - 1)
    for path, length in cuts.items():
        path_candidates = {x_id[cell] for cell in path if cell in x_id}
        terms = {distance_var: 1.0}
        for j in path_candidates:
            terms[j] = terms.get(j, 0.0) - big_m
        add_row(terms, ub=float(length))
    outgoing: dict[Coord, list[int]] = {v: [] for v in nodes}
    incoming: dict[Coord, list[int]] = {v: [] for v in nodes}
    for arc_index, (u, v) in enumerate(arcs):
        flow = flow_offset + arc_index
        outgoing[u].append(flow)
        incoming[v].append(flow)
        if u in x_id:
            add_row({flow: 1.0, x_id[u]: 1.0}, ub=1.0)
        if v in x_id:
            add_row({flow: 1.0, x_id[v]: 1.0}, ub=1.0)
    for v in nodes:
        terms: dict[int, float] = {}
        for flow in outgoing[v]:
            terms[flow] = terms.get(flow, 0.0) + 1.0
        for flow in incoming[v]:
            terms[flow] = terms.get(flow, 0.0) - 1.0
        demand = 1.0 if v == instance.start else -1.0 if v == instance.goal else 0.0
        add_row(terms, lb=demand, ub=demand)
    matrix = coo_matrix((coefficients, (row_indices, col_indices)), shape=(len(row_lower), nvars)).tocsr()
    constraints = LinearConstraint(matrix, np.asarray(row_lower), np.asarray(row_upper))
    options: dict[str, float | bool] = {'disp': bool(display), 'mip_rel_gap': 0.0}
    if time_limit is not None:
        options['time_limit'] = float(time_limit)
    result = milp(c=objective, integrality=integrality, bounds=Bounds(lower, upper), constraints=constraints, options=options)
    statuses = {0: 'optimal', 1: 'limit', 2: 'infeasible', 3: 'unbounded', 4: 'solver_error'}
    status = statuses.get(int(result.status), f'unknown_{result.status}')
    objective_bound = _optional_float(getattr(result, 'mip_dual_bound', None))
    distance_bound = -objective_bound if objective_bound is not None else None
    if result.x is None:
        return _MasterResult(status=status, blocks=None, target_distance=None, distance_upper_bound=distance_bound, message=str(result.message), explored_nodes=_optional_int(getattr(result, 'mip_node_count', None)))
    selected = tuple((cell for cell in candidates if result.x[x_id[cell]] > 0.5))
    if len(selected) != instance.blocks_to_add:
        raise RuntimeError('master solver returned the wrong number of added blocks')
    target = int(round(float(result.x[distance_var])))
    return _MasterResult(status=status, blocks=selected, target_distance=target, distance_upper_bound=distance_bound, message=str(result.message), explored_nodes=_optional_int(getattr(result, 'mip_node_count', None)))

def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if isfinite(number) else None

def _optional_int(value: object) -> int | None:
    return int(value) if value is not None and isfinite(float(value)) else None
