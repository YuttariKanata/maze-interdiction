from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .core import Coord, Instance, shortest_path


@dataclass(frozen=True, slots=True)
class SolveResult:
    blocks: tuple[Coord, ...]
    distance: int | None
    path: tuple[Coord, ...]
    status: str
    optimal: bool
    message: str
    solve_time: float
    mip_gap: float | None
    distance_upper_bound: float | None
    explored_nodes: int | None
    method: str = "potential-flow-milp"
    cuts_added: int = 0


def solve_milp(
    instance: Instance,
    *,
    time_limit: float | None = 60.0,
    mip_rel_gap: float = 0.0,
    display: bool = False,
) -> SolveResult:
    """Exact potential-dual MILP with a unit-flow reachability certificate."""
    if time_limit is not None and time_limit <= 0:
        raise ValueError("time_limit must be positive or None")
    if mip_rel_gap < 0:
        raise ValueError("mip_rel_gap cannot be negative")

    nodes = tuple(
        (r, c)
        for r in range(instance.rows)
        for c in range(instance.cols)
        if (r, c) not in instance.fixed_blocks
    )
    node_id = {cell: i for i, cell in enumerate(nodes)}
    n = len(nodes)
    candidates = instance.available_cells
    q = len(candidates)
    k = instance.blocks_to_add
    if n < 2 or k > q:
        raise ValueError("invalid model size or insufficient eligible cells")
    x_id = {cell: i for i, cell in enumerate(candidates)}

    undirected_edges: list[tuple[Coord, Coord]] = []
    edge_id: dict[tuple[Coord, Coord], int] = {}
    node_set = set(nodes)
    for u in nodes:
        r, c = u
        for v in ((r + 1, c), (r, c + 1)):
            if v in node_set:
                edge_id[u, v] = len(undirected_edges)
                undirected_edges.append((u, v))

    arcs: list[tuple[Coord, Coord]] = []
    arc_edge: list[int] = []
    for u in nodes:
        r, c = u
        for v in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if v in node_set:
                key = (u, v) if node_id[u] < node_id[v] else (v, u)
                arcs.append((u, v))
                arc_edge.append(edge_id[key])

    e, a = len(undirected_edges), len(arcs)
    z_offset = q
    p_offset = q + e
    f_offset = q + e + n
    nvars = q + e + n + a

    def zvar(edge_index: int) -> int:
        return z_offset + edge_index

    def pvar(cell: Coord) -> int:
        return p_offset + node_id[cell]

    def xvar(cell: Coord) -> int | None:
        return x_id.get(cell)

    def fvar(arc_index: int) -> int:
        return f_offset + arc_index

    objective = np.zeros(nvars, dtype=float)
    objective[pvar(instance.goal)] = -1.0
    lower = np.zeros(nvars, dtype=float)
    upper = np.ones(nvars, dtype=float)
    integrality = np.zeros(nvars, dtype=np.uint8)
    integrality[:q] = 1
    upper[p_offset : p_offset + n] = float(n - 1)
    start_p = pvar(instance.start)
    lower[start_p] = upper[start_p] = 0.0

    row_indices: list[int] = []
    col_indices: list[int] = []
    coefficients: list[float] = []
    row_lower: list[float] = []
    row_upper: list[float] = []

    def add_row(
        terms: dict[int, float],
        lb: float = -np.inf,
        ub: float = np.inf,
    ) -> None:
        row = len(row_lower)
        for col, value in terms.items():
            if value:
                row_indices.append(row)
                col_indices.append(col)
                coefficients.append(value)
        row_lower.append(lb)
        row_upper.append(ub)

    add_row({j: 1.0 for j in range(q)}, lb=float(k), ub=float(k))

    # z_e is the exact OR of the two endpoint block choices.
    for edge_index, (u, v) in enumerate(undirected_edges):
        z = zvar(edge_index)
        xu, xv = xvar(u), xvar(v)
        left, right, both = {z: 1.0}, {z: 1.0}, {z: 1.0}
        if xu is not None:
            left[xu] = -1.0
            both[xu] = -1.0
        if xv is not None:
            right[xv] = -1.0
            both[xv] = -1.0
        add_row(left, lb=0.0)
        add_row(right, lb=0.0)
        add_row(both, ub=0.0)

    # Shortest-path LP dual: p[v] - p[u] <= 1 on each open directed arc.
    big_m = max(0, n - 2)
    for arc_index, (u, v) in enumerate(arcs):
        add_row(
            {
                pvar(v): 1.0,
                pvar(u): -1.0,
                zvar(arc_edge[arc_index]): -big_m,
            },
            ub=1.0,
        )

    outgoing: dict[Coord, list[int]] = {v: [] for v in nodes}
    incoming: dict[Coord, list[int]] = {v: [] for v in nodes}
    for j, (u, v) in enumerate(arcs):
        flow = fvar(j)
        outgoing[u].append(flow)
        incoming[v].append(flow)
        xu, xv = xvar(u), xvar(v)
        if xu is not None:
            add_row({flow: 1.0, xu: 1.0}, ub=1.0)
        if xv is not None:
            add_row({flow: 1.0, xv: 1.0}, ub=1.0)

    # A unit s-t flow certifies that the selected layout is connected.
    for v in nodes:
        terms: dict[int, float] = {}
        for flow in outgoing[v]:
            terms[flow] = terms.get(flow, 0.0) + 1.0
        for flow in incoming[v]:
            terms[flow] = terms.get(flow, 0.0) - 1.0
        demand = 1.0 if v == instance.start else -1.0 if v == instance.goal else 0.0
        add_row(terms, lb=demand, ub=demand)

    matrix = coo_matrix(
        (coefficients, (row_indices, col_indices)),
        shape=(len(row_lower), nvars),
    ).tocsr()
    constraints = LinearConstraint(
        matrix,
        np.asarray(row_lower, dtype=float),
        np.asarray(row_upper, dtype=float),
    )
    options: dict[str, float | bool] = {
        "mip_rel_gap": float(mip_rel_gap),
        "disp": bool(display),
    }
    if time_limit is not None:
        options["time_limit"] = float(time_limit)

    started = perf_counter()
    result = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=constraints,
        options=options,
    )
    elapsed = perf_counter() - started
    statuses = {0: "optimal", 1: "limit", 2: "infeasible", 3: "unbounded", 4: "solver_error"}
    status = statuses.get(int(result.status), f"unknown_{result.status}")
    gap = _optional_float(getattr(result, "mip_gap", None))
    bound = _distance_bound(getattr(result, "mip_dual_bound", None))
    nodes_explored = _optional_int(getattr(result, "mip_node_count", None))

    if result.x is None:
        return SolveResult(
            blocks=(),
            distance=None,
            path=(),
            status=status,
            optimal=False,
            message=str(result.message),
            solve_time=elapsed,
            mip_gap=gap,
            distance_upper_bound=bound,
            explored_nodes=nodes_explored,
        )

    selected = tuple(cell for cell in candidates if result.x[x_id[cell]] > 0.5)
    if len(selected) != k:
        raise RuntimeError(f"solver returned {len(selected)} blocks, expected exactly {k}")
    measured = shortest_path(instance, selected)
    if not measured.reachable:
        raise RuntimeError("MILP returned a disconnected board; model validation failed")

    return SolveResult(
        blocks=tuple(sorted(selected)),
        distance=measured.distance,
        path=measured.path,
        status=status,
        optimal=status == "optimal",
        message=str(result.message),
        solve_time=elapsed,
        mip_gap=gap,
        distance_upper_bound=bound,
        explored_nodes=nodes_explored,
    )


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if isfinite(number) else None


def _distance_bound(value: object) -> float | None:
    objective_bound = _optional_float(value)
    return -objective_bound if objective_bound is not None else None


def _optional_int(value: object) -> int | None:
    return int(value) if value is not None and isfinite(float(value)) else None
