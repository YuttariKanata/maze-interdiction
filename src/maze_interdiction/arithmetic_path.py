from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True, slots=True)
class Operation:
    kind: str
    value: int

    @property
    def label(self) -> str:
        if self.kind == "multiply":
            return f"×{self.value}"
        return f"{self.value:+d}"

    def apply(self, current: int) -> int:
        if self.kind == "multiply":
            return current * self.value
        return current + self.value


@dataclass(frozen=True, slots=True)
class ArithmeticBoard:
    cells: tuple[tuple[Operation, ...], ...]

    def __post_init__(self) -> None:
        if not self.cells or not self.cells[0]:
            raise ValueError("arithmetic board must not be empty")
        width = len(self.cells[0])
        if any(len(row) != width for row in self.cells):
            raise ValueError("all arithmetic board rows must have the same width")

    @property
    def rows(self) -> int:
        return len(self.cells)

    @property
    def cols(self) -> int:
        return len(self.cells[0])

    @property
    def size(self) -> int:
        return self.rows * self.cols

    def operation(self, cell: tuple[int, int]) -> Operation:
        r, c = cell
        return self.cells[r][c]

    def neighbors(self, cell: tuple[int, int]) -> tuple[tuple[int, int], ...]:
        r, c = cell
        result = []
        if r > 0:
            result.append((r - 1, c))
        if r + 1 < self.rows:
            result.append((r + 1, c))
        if c > 0:
            result.append((r, c - 1))
        if c + 1 < self.cols:
            result.append((r, c + 1))
        return tuple(result)

    def coordinate(self, index: int) -> tuple[int, int]:
        return divmod(index, self.cols)

    def index(self, cell: tuple[int, int]) -> int:
        r, c = cell
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            raise ValueError(f"cell outside board: {cell}")
        return r * self.cols + c


@dataclass(frozen=True, slots=True)
class ArithmeticResult:
    value: int | None
    path: tuple[tuple[int, int], ...]
    status: str
    optimal: bool
    best_bound: float
    solve_time: float
    explored_nodes: int = 0


def _parse_operation(token: str, line_number: int) -> Operation:
    normalized = token.replace("×", "*").replace("−", "-").replace("–", "-")
    if normalized.startswith(("*", "x", "X")):
        raw = normalized[1:]
        if not re.fullmatch(r"[+-]?\d+", raw):
            raise ValueError(f"line {line_number}: invalid multiplication tile {token!r}")
        return Operation("multiply", int(raw))

    if not re.fullmatch(r"[+-]?\d+", normalized):
        raise ValueError(f"line {line_number}: invalid tile {token!r}")
    return Operation("add", int(normalized))


def load_arithmetic_board(path: str | Path) -> ArithmeticBoard:
    source = Path(path)
    rows: list[tuple[Operation, ...]] = []
    for line_number, raw_line in enumerate(
        source.read_text(encoding="utf-8-sig").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line:
            continue
        rows.append(
            tuple(_parse_operation(token, line_number) for token in line.split())
        )
    if not rows:
        raise ValueError("arithmetic board is empty")
    return ArithmeticBoard(tuple(rows))


def evaluate_path(
    board: ArithmeticBoard,
    path: Iterable[tuple[int, int]],
) -> int:
    cells = tuple(path)
    if not cells:
        raise ValueError("path must contain at least one cell")
    if len(set(cells)) != len(cells):
        raise ValueError("path cannot visit the same cell twice")

    value = 0
    previous: tuple[int, int] | None = None
    for cell in cells:
        board.index(cell)
        if previous is not None and cell not in board.neighbors(previous):
            raise ValueError(f"non-adjacent consecutive cells: {previous} -> {cell}")
        value = board.operation(cell).apply(value)
        previous = cell
    return value


def render_arithmetic_board(
    board: ArithmeticBoard,
    path: Iterable[tuple[int, int]] = (),
) -> str:
    order = {cell: i + 1 for i, cell in enumerate(path)}
    lines: list[str] = []
    for r in range(board.rows):
        tokens = []
        for c in range(board.cols):
            cell = (r, c)
            operation = board.operation(cell).label
            if cell in order:
                tokens.append(f"{order[cell]:02d}:{operation}")
            else:
                tokens.append(f"   {operation}")
        lines.append("  ".join(tokens))
    return "\n".join(lines)


def _value_bound(board: ArithmeticBoard) -> int:
    additive_sum = sum(
        abs(op.value)
        for row in board.cells
        for op in row
        if op.kind == "add"
    )
    multiplier_product = math.prod(
        max(1, abs(op.value))
        for row in board.cells
        for op in row
        if op.kind == "multiply"
    )
    bound = max(1, additive_sum * multiplier_product)
    if bound >= 2**62:
        raise ValueError(
            "arithmetic values are too large for the CP-SAT integer domain"
        )
    return bound


def solve_arithmetic_path_cp_sat(
    board: ArithmeticBoard,
    *,
    time_limit: float = 60.0,
    workers: int = 8,
    random_seed: int = 1,
    log_search: bool = False,
) -> ArithmeticResult:
    if time_limit <= 0:
        raise ValueError("time_limit must be positive")
    if workers <= 0:
        raise ValueError("workers must be positive")

    try:
        from ortools.sat.python import cp_model
    except ImportError as error:
        raise RuntimeError(
            "the arithmetic path solver requires OR-Tools; run "
            "'uv sync --extra dev --extra cp-sat' with Python 3.12–3.14"
        ) from error

    started = time.perf_counter()
    n = board.size
    bound = _value_bound(board)
    model = cp_model.CpModel()

    # active[k] says that position k exists. The active positions form a prefix.
    active = [model.NewBoolVar(f"active_{k}") for k in range(n)]
    selected = [
        [model.NewBoolVar(f"at_{k}_{v}") for v in range(n)]
        for k in range(n)
    ]
    values = [
        model.NewIntVar(-bound, bound, f"value_{k}")
        for k in range(n + 1)
    ]

    model.Add(active[0] == 1)
    model.Add(values[0] == 0)

    for k in range(n):
        model.Add(sum(selected[k]) == active[k])
        if k + 1 < n:
            model.Add(active[k + 1] <= active[k])

        model.Add(values[k + 1] == values[k]).OnlyEnforceIf(active[k].Not())

        for v in range(n):
            cell = board.coordinate(v)
            op = board.operation(cell)
            if op.kind == "add":
                model.Add(values[k + 1] == values[k] + op.value).OnlyEnforceIf(
                    selected[k][v]
                )
            else:
                model.Add(values[k + 1] == values[k] * op.value).OnlyEnforceIf(
                    selected[k][v]
                )

    # A board cell may occur at most once in the path.
    for v in range(n):
        model.Add(sum(selected[k][v] for k in range(n)) <= 1)

    # Consecutive path positions must be orthogonally adjacent.
    for k in range(n - 1):
        for v in range(n):
            neighbors = [
                board.index(cell)
                for cell in board.neighbors(board.coordinate(v))
            ]
            model.Add(
                sum(selected[k][u] for u in neighbors) >= selected[k + 1][v]
            )

    model.Maximize(values[n])

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = random_seed
    solver.parameters.log_search_progress = log_search
    status_code = solver.Solve(model)
    elapsed = time.perf_counter() - started

    status = solver.StatusName(status_code)
    if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return ArithmeticResult(
            value=None,
            path=(),
            status=status,
            optimal=False,
            best_bound=solver.BestObjectiveBound(),
            solve_time=elapsed,
        )

    path: list[tuple[int, int]] = []
    for k in range(n):
        if not solver.BooleanValue(active[k]):
            break
        chosen = next(v for v in range(n) if solver.BooleanValue(selected[k][v]))
        path.append(board.coordinate(chosen))

    exact_value = evaluate_path(board, path)
    reported_value = solver.Value(values[n])
    if exact_value != reported_value:
        raise RuntimeError(
            f"internal verification failed: route evaluates to {exact_value}, "
            f"solver reported {reported_value}"
        )

    return ArithmeticResult(
        value=exact_value,
        path=tuple(path),
        status=status,
        optimal=status_code == cp_model.OPTIMAL,
        best_bound=solver.BestObjectiveBound(),
        solve_time=elapsed,
    )


def solve_arithmetic_path(
    board: ArithmeticBoard,
    *,
    time_limit: float = 60.0,
    workers: int = 8,
    random_seed: int = 1,
    log_search: bool = False,
) -> ArithmeticResult:
    """Solve exactly using branch-and-bound with an admissible arithmetic bound."""
    del workers, random_seed, log_search  # API-compatible with the CP-SAT backend.
    if time_limit <= 0:
        raise ValueError("time_limit must be positive")

    multipliers = [
        op.value
        for row in board.cells
        for op in row
        if op.kind == "multiply"
    ]
    if any(factor < 1 for factor in multipliers):
        raise ValueError(
            "branch-bound requires multiplication factors >= 1; "
            "use --method cp-sat for other factors"
        )

    n = board.size
    operations = tuple(op for row in board.cells for op in row)
    adjacency: list[tuple[int, ...]] = []
    for index in range(n):
        r, c = divmod(index, board.cols)
        neighbors = []
        if r > 0:
            neighbors.append(index - board.cols)
        if r + 1 < board.rows:
            neighbors.append(index + board.cols)
        if c > 0:
            neighbors.append(index - 1)
        if c + 1 < board.cols:
            neighbors.append(index + 1)
        adjacency.append(tuple(neighbors))

    best_value: int | None = None
    best_path: tuple[int, ...] = ()
    current_path: list[int] = []
    # Same visited set and endpoint means identical possible suffixes.
    # A larger accumulator dominates because all remaining multipliers
    # have positive factors.
    memo: dict[tuple[int, int], int] = {}
    explored = 0
    timed_out = False
    started = time.perf_counter()
    deadline = started + time_limit

    def apply(index: int, value: int) -> int:
        operation = operations[index]
        return (
            value * operation.value
            if operation.kind == "multiply"
            else value + operation.value
        )

    def upper_bound(last: int, visited: int, value: int) -> int:
        # Find the connected component reachable without crossing visited cells.
        seen = visited
        queue: list[int] = []
        for nxt in adjacency[last]:
            bit = 1 << nxt
            if not (seen & bit):
                seen |= bit
                queue.append(nxt)

        positive_sum = 0
        multiplier_product = 1
        cursor = 0
        while cursor < len(queue):
            index = queue[cursor]
            cursor += 1
            operation = operations[index]
            if operation.kind == "multiply":
                multiplier_product *= operation.value
            elif operation.value > 0:
                positive_sum += operation.value

            for nxt in adjacency[index]:
                bit = 1 << nxt
                if not (seen & bit):
                    seen |= bit
                    queue.append(nxt)

        relaxed = value + positive_sum
        return max(relaxed, relaxed * multiplier_product)

    def branch_score(index: int) -> int:
        operation = operations[index]
        if operation.kind == "multiply":
            return 0
        if operation.value > 0:
            return 1000 + operation.value
        return -1000 + operation.value

    def visit(last: int, visited: int, value: int) -> None:
        nonlocal best_value, best_path, explored, timed_out
        explored += 1
        if (explored & 1023) == 0 and time.perf_counter() >= deadline:
            timed_out = True
            return

        if best_value is None or value > best_value:
            best_value = value
            best_path = tuple(current_path)

        if upper_bound(last, visited, value) <= best_value:
            return

        key = (visited, last)
        previous = memo.get(key)
        if previous is not None and previous >= value:
            return
        memo[key] = value

        candidates = [
            nxt for nxt in adjacency[last]
            if not (visited & (1 << nxt))
        ]
        candidates.sort(key=branch_score, reverse=True)

        for nxt in candidates:
            current_path.append(nxt)
            visit(nxt, visited | (1 << nxt), apply(nxt, value))
            current_path.pop()
            if timed_out:
                return

    starts = sorted(range(n), key=branch_score, reverse=True)
    for start_cell in starts:
        current_path.append(start_cell)
        visit(start_cell, 1 << start_cell, apply(start_cell, 0))
        current_path.pop()
        if timed_out:
            break

    if best_value is None:
        raise RuntimeError("branch-and-bound failed to produce a nonempty path")

    if timed_out:
        # Global relaxation: all positive additions, then all multipliers.
        all_positive = sum(
            op.value
            for op in operations
            if op.kind == "add" and op.value > 0
        )
        all_multipliers = math.prod(multipliers)
        global_bound = max(all_positive, all_positive * all_multipliers)
        best_bound = max(float(best_value), float(global_bound))
        status = "FEASIBLE"
        optimal = False
    else:
        best_bound = float(best_value)
        status = "OPTIMAL"
        optimal = True

    path = tuple(board.coordinate(index) for index in best_path)
    verified = evaluate_path(board, path)
    if verified != best_value:
        raise RuntimeError(
            f"internal verification failed: route evaluates to {verified}, "
            f"solver reported {best_value}"
        )

    return ArithmeticResult(
        value=best_value,
        path=path,
        status=status,
        optimal=optimal,
        best_bound=best_bound,
        solve_time=time.perf_counter() - started,
        explored_nodes=explored,
    )
