from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .core import Coord, Instance
from .milp import SolveResult


def _coord(value: Any, field: str) -> Coord:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(not isinstance(part, int) or isinstance(part, bool) for part in value)
    ):
        raise ValueError(f"{field} must be a two-element integer array [row, col]")
    return (value[0], value[1])


def _load_text_instance(source: Path, blocks_to_add: int | None) -> Instance:
    grid: list[str] = []
    file_budget: int | None = None

    for line_number, raw_line in enumerate(
        source.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue

        budget_match = re.fullmatch(r"left\\s*:\\s*(\\d+)", line, flags=re.IGNORECASE)
        if budget_match:
            if file_budget is not None:
                raise ValueError(f"line {line_number}: duplicate left: entry")
            file_budget = int(budget_match.group(1))
            continue

        invalid = sorted(set(line) - {".", "#", "S", "G"})
        if invalid:
            raise ValueError(
                f"line {line_number}: unexpected character(s) {''.join(invalid)!r}; "
                "use only '.', '#', 'S', and 'G', or add a final 'left:N' line"
            )
        grid.append(line)

    if not grid:
        raise ValueError("text maze is empty")
    cols = len(grid[0])
    if cols == 0 or any(len(row) != cols for row in grid):
        widths = [len(row) for row in grid]
        raise ValueError(f"text maze rows must have equal nonzero width; got {widths}")

    starts = [(r, c) for r, row in enumerate(grid) for c, char in enumerate(row) if char == "S"]
    goals = [(r, c) for r, row in enumerate(grid) for c, char in enumerate(row) if char == "G"]
    if len(starts) != 1:
        raise ValueError(f"text maze must contain exactly one S; found {len(starts)}")
    if len(goals) != 1:
        raise ValueError(f"text maze must contain exactly one G; found {len(goals)}")

    fixed = frozenset(
        (r, c)
        for r, row in enumerate(grid)
        for c, char in enumerate(row)
        if char == "#"
    )
    budget = blocks_to_add if blocks_to_add is not None else file_budget

    return Instance(
        rows=len(grid),
        cols=cols,
        start=starts[0],
        goal=goals[0],
        fixed_blocks=fixed,
        blocks_to_add=budget,
        name=source.stem,
    )


def load_instance(
    path: str | Path,
    blocks_to_add: int | None = None,
) -> Instance:
    source = Path(path)
    if source.suffix.lower() in {".txt", ".maze"}:
        return _load_text_instance(source, blocks_to_add)

    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("instance JSON must contain an object")
    required = {"rows", "cols", "start", "goal", "fixed_blocks", "blocks_to_add"}
    missing = sorted(required - data.keys())
    if missing:
        raise ValueError(f"missing required fields: {', '.join(missing)}")

    fixed_raw = data["fixed_blocks"]
    if not isinstance(fixed_raw, list):
        raise ValueError("fixed_blocks must be an array of [row, col] coordinates")
    fixed = tuple(_coord(cell, "fixed_blocks entry") for cell in fixed_raw)
    if len(set(fixed)) != len(fixed):
        raise ValueError("fixed_blocks contains duplicate coordinates")

    rows, cols, file_budget = data["rows"], data["cols"], data["blocks_to_add"]
    for name, value in (("rows", rows), ("cols", cols), ("blocks_to_add", file_budget)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer")
    budget = blocks_to_add if blocks_to_add is not None else file_budget

    return Instance(
        rows=rows,
        cols=cols,
        start=_coord(data["start"], "start"),
        goal=_coord(data["goal"], "goal"),
        fixed_blocks=frozenset(fixed),
        blocks_to_add=budget,
        name=str(data.get("name", source.stem)),
    )


def save_solution(path: str | Path, instance: Instance, result: SolveResult) -> None:
    if instance.blocks_to_add is None:
        raise ValueError("cannot save a solution when blocks_to_add is unspecified")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "instance": instance.name,
        "rows": instance.rows,
        "cols": instance.cols,
        "start": list(instance.start),
        "goal": list(instance.goal),
        "fixed_blocks": [list(cell) for cell in sorted(instance.fixed_blocks)],
        "blocks_to_add": instance.blocks_to_add,
        "added_blocks": [list(cell) for cell in result.blocks],
        "shortest_distance": result.distance,
        "shortest_path": [list(cell) for cell in result.path],
        "solver": result.method,
        "cuts_added": result.cuts_added,
        "status": result.status,
        "optimal": result.optimal,
        "message": result.message,
        "solve_time_seconds": result.solve_time,
        "mip_gap": result.mip_gap,
        "distance_upper_bound": result.distance_upper_bound,
        "explored_nodes": result.explored_nodes,
    }
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
