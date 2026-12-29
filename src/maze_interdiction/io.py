from __future__ import annotations

import json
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


def load_instance(path: str | Path) -> Instance:
    source = Path(path)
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

    rows, cols, count = data["rows"], data["cols"], data["blocks_to_add"]
    for name, value in (("rows", rows), ("cols", cols), ("blocks_to_add", count)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer")

    return Instance(
        rows=rows,
        cols=cols,
        start=_coord(data["start"], "start"),
        goal=_coord(data["goal"], "goal"),
        fixed_blocks=frozenset(fixed),
        blocks_to_add=count,
        name=str(data.get("name", source.stem)),
    )


def save_solution(path: str | Path, instance: Instance, result: SolveResult) -> None:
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
