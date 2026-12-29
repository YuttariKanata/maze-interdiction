from __future__ import annotations

from math import isfinite
from time import perf_counter

from .core import Coord, Instance, shortest_path
from .milp import SolveResult


def solve_cp_sat(
    instance: Instance,
    *,
    time_limit: float | None = 60.0,
    workers: int = 8,
    random_seed: int = 1,
    log_search: bool = False,
) -> SolveResult:
    """Solve the exact potential/flow model with OR-Tools CP-SAT.

    Unlike the MILP backend, edge constraints are enforced conditionally when
    both endpoints are open; this avoids a big-M relaxation. All CP-SAT
    variables are integral, including unit flow on directed arcs.
    """
    try:
        from ortools.sat.python import cp_model
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise RuntimeError(
            "CP-SAT backend requires the optional dependency; run `uv sync --extra cp-sat`."
        ) from exc

    if time_limit is not None and time_limit <= 0:
        raise ValueError("time_limit must be positive or None")
    if workers < 1:
        raise ValueError("workers must be positive")

    nodes = tuple(
        (r, c)
        for r in range(instance.rows)
        for c in range(instance.cols)
        if (r, c) not in instance.fixed_blocks
    )
    node_set = set(nodes)
    candidates = instance.available_cells
    if instance.blocks_to_add > len(candidates):
        raise ValueError("not enough cells available for added blocks")

    arcs: list[tuple[Coord, Coord]] = []
    for u in nodes:
        r, c = u
        for v in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if v in node_set:
                arcs.append((u, v))

    model = cp_model.CpModel()
    x = {cell: model.NewBoolVar(f"block_{cell[0]}_{cell[1]}") for cell in candidates}
    potential = {
        cell: model.NewIntVar(0, len(nodes) - 1, f"p_{cell[0]}_{cell[1]}")
        for cell in nodes
    }
    flow = {
        arc: model.NewBoolVar(f"f_{i}")
        for i, arc in enumerate(arcs)
    }

    model.Add(sum(x.values()) == instance.blocks_to_add)
    model.Add(potential[instance.start] == 0)

    def open_literal(cell: Coord):
        return x[cell].Not() if cell in x else None

    # Conditional shortest-path dual constraints. On each directed arc u -> v,
    # p[v]-p[u] <= 1 applies exactly when both endpoints remain open.
    for u, v in arcs:
        literals = [lit for lit in (open_literal(u), open_literal(v)) if lit is not None]
        constraint = model.Add(potential[v] - potential[u] <= 1)
        if literals:
            constraint.OnlyEnforceIf(literals)

        f = flow[(u, v)]
        if u in x:
            model.Add(f <= 1 - x[u])
        if v in x:
            model.Add(f <= 1 - x[v])

    outgoing: dict[Coord, list] = {cell: [] for cell in nodes}
    incoming: dict[Coord, list] = {cell: [] for cell in nodes}
    for u, v in arcs:
        outgoing[u].append(flow[(u, v)])
        incoming[v].append(flow[(u, v)])

    for cell in nodes:
        demand = 1 if cell == instance.start else -1 if cell == instance.goal else 0
        model.Add(sum(outgoing[cell]) - sum(incoming[cell]) == demand)

    model.Maximize(potential[instance.goal])

    solver = cp_model.CpSolver()
    if time_limit is not None:
        solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = random_seed
    solver.parameters.log_search_progress = log_search

    started = perf_counter()
    status_code = solver.Solve(model)
    elapsed = perf_counter() - started

    statuses = {
        cp_model.OPTIMAL: "optimal",
        cp_model.FEASIBLE: "feasible",
        cp_model.INFEASIBLE: "infeasible",
        cp_model.MODEL_INVALID: "model_invalid",
        cp_model.UNKNOWN: "limit",
    }
    status = statuses.get(status_code, f"unknown_{status_code}")
    has_solution = status_code in (cp_model.OPTIMAL, cp_model.FEASIBLE)

    if not has_solution:
        return SolveResult(
            blocks=(),
            distance=None,
            path=(),
            status=status,
            optimal=False,
            message=solver.ResponseStats(),
            solve_time=elapsed,
            mip_gap=None,
            distance_upper_bound=_optional_float(solver.BestObjectiveBound()),
            explored_nodes=int(solver.NumBranches()),
            method="cp-sat-potential-flow",
        )

    selected = tuple(cell for cell in candidates if solver.Value(x[cell]))
    measured = shortest_path(instance, selected)
    if not measured.reachable or measured.distance is None:
        raise RuntimeError("CP-SAT returned a disconnected board; model validation failed")

    model_distance = int(solver.Value(potential[instance.goal]))
    if model_distance != measured.distance:
        raise RuntimeError(
            f"potential objective {model_distance} differs from BFS distance {measured.distance}"
        )

    return SolveResult(
        blocks=tuple(sorted(selected)),
        distance=measured.distance,
        path=measured.path,
        status=status,
        optimal=status == "optimal",
        message=solver.ResponseStats(),
        solve_time=elapsed,
        mip_gap=None,
        distance_upper_bound=_optional_float(solver.BestObjectiveBound()),
        explored_nodes=int(solver.NumBranches()),
        method="cp-sat-potential-flow",
    )


def _optional_float(value: object) -> float | None:
    number = float(value)
    return number if isfinite(number) else None
