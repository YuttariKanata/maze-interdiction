from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable

Coord = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Instance:
    rows: int
    cols: int
    start: Coord
    goal: Coord
    fixed_blocks: frozenset[Coord]
    blocks_to_add: int | None
    name: str = "unnamed"

    def __post_init__(self) -> None:
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError("rows and cols must be positive")
        if self.start == self.goal:
            raise ValueError("start and goal must be distinct")
        if not self.in_bounds(self.start) or not self.in_bounds(self.goal):
            raise ValueError("start and goal must be inside the board")
        if self.start in self.fixed_blocks or self.goal in self.fixed_blocks:
            raise ValueError("start and goal cannot be fixed blocks")
        if any(not self.in_bounds(cell) for cell in self.fixed_blocks):
            raise ValueError("fixed block outside the board")
        if self.blocks_to_add is not None:
            if self.blocks_to_add < 0:
                raise ValueError("blocks_to_add cannot be negative")
            available = self.rows * self.cols - len(self.fixed_blocks) - 2
            if self.blocks_to_add > available:
                raise ValueError("more blocks requested than available cells")

    def in_bounds(self, cell: Coord) -> bool:
        r, c = cell
        return 0 <= r < self.rows and 0 <= c < self.cols

    @property
    def available_cells(self) -> tuple[Coord, ...]:
        return tuple(
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in self.fixed_blocks
            and (r, c) != self.start
            and (r, c) != self.goal
        )


@dataclass(frozen=True, slots=True)
class PathResult:
    distance: int | None
    path: tuple[Coord, ...]

    @property
    def reachable(self) -> bool:
        return self.distance is not None


def neighbors(cell: Coord, rows: int, cols: int) -> Iterable[Coord]:
    r, c = cell
    if r > 0:
        yield (r - 1, c)
    if r + 1 < rows:
        yield (r + 1, c)
    if c > 0:
        yield (r, c - 1)
    if c + 1 < cols:
        yield (r, c + 1)


def shortest_path(
    instance: Instance,
    additional_blocks: Iterable[Coord] = (),
) -> PathResult:
    """Return an exact shortest path; distance counts moves (edges), not cells."""
    added = frozenset(additional_blocks)
    if any(not instance.in_bounds(cell) for cell in added):
        raise ValueError("additional block outside the board")
    if added & instance.fixed_blocks:
        raise ValueError("additional blocks overlap fixed blocks")
    if instance.start in added or instance.goal in added:
        raise ValueError("start and goal cannot receive additional blocks")
    blocked = instance.fixed_blocks | added

    queue: deque[Coord] = deque([instance.start])
    parent: dict[Coord, Coord | None] = {instance.start: None}

    while queue:
        current = queue.popleft()
        if current == instance.goal:
            path: list[Coord] = []
            node: Coord | None = current
            while node is not None:
                path.append(node)
                node = parent[node]
            path.reverse()
            return PathResult(len(path) - 1, tuple(path))

        for nxt in neighbors(current, instance.rows, instance.cols):
            if nxt in blocked or nxt in parent:
                continue
            parent[nxt] = current
            queue.append(nxt)

    return PathResult(None, ())


def render_board(
    instance: Instance,
    additional_blocks: Iterable[Coord] = (),
    path: Iterable[Coord] = (),
) -> str:
    """Render a compact ASCII board. Coordinates are zero-based internally."""
    added = frozenset(additional_blocks)
    path_cells = frozenset(path)
    rows: list[str] = []
    for r in range(instance.rows):
        chars: list[str] = []
        for c in range(instance.cols):
            cell = (r, c)
            if cell == instance.start:
                char = "S"
            elif cell == instance.goal:
                char = "G"
            elif cell in instance.fixed_blocks:
                char = "#"
            elif cell in added:
                char = "X"
            elif cell in path_cells:
                char = "+"
            else:
                char = "."
            chars.append(char)
        rows.append("".join(chars))
    return "\n".join(rows)
