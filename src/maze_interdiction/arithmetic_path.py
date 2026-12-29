from __future__ import annotations

import json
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


def solve_arithmetic_path(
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
