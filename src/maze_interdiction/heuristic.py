from __future__ import annotations

import math
import random
from time import perf_counter

from .core import Coord, Instance, shortest_path
from .milp import SolveResult


def solve_anneal(
    instance: Instance,
    *,
    time_limit: float = 10.0,
    iterations: int = 100_000,
    seed: int = 1,
    initial_blocks: tuple[Coord, ...] | None = None,
    restart_every: int = 2_000,
) -> SolveResult:
    """Path-aware simulated annealing with exact BFS scoring.

    A move swaps one to four selected blocks with currently empty cells. Most
    proposals deliberately place new blocks on the current shortest path; the
    remainder explore the full board. Invalid (disconnected) layouts are
    rejected. This is a heuristic and never claims optimality.
    """
    if time_limit <= 0:
        raise ValueError("time_limit must be positive")
    if iterations < 1 or restart_every < 1:
        raise ValueError("iterations and restart_every must be positive")

    rng = random.Random(seed)
    started = perf_counter()
    candidates = instance.available_cells
    candidate_set = set(candidates)
    k = instance.blocks_to_add

    def feasible_layout(cells: tuple[Coord, ...] | list[Coord]) -> bool:
        return len(cells) == k and len(set(cells)) == k and set(cells) <= candidate_set

    if initial_blocks is not None:
        if not feasible_layout(initial_blocks):
            raise ValueError("initial_blocks must contain exactly K distinct eligible cells")
        initial = tuple(initial_blocks)
        initial_path = shortest_path(instance, initial)
        if not initial_path.reachable:
            raise ValueError("initial_blocks disconnect the goal")
    else:
        initial = _random_feasible_layout(instance, rng)
        if initial is None:
            return SolveResult(
                blocks=(),
                distance=None,
                path=(),
                status="no_initial_feasible_solution",
                optimal=False,
                message="Could not construct a connected initial placement; try an exact backend.",
                solve_time=perf_counter() - started,
                mip_gap=None,
                distance_upper_bound=None,
                explored_nodes=None,
                method="path-aware-annealing",
            )
        initial_path = shortest_path(instance, initial)

    assert initial_path.distance is not None
    current = set(initial)
    current_distance = initial_path.distance
    current_path = initial_path.path
    best = set(current)
    best_distance = current_distance
    best_path = current_path

    feasible_moves = 0
    accepted_moves = 0
    best_iteration = 0

    for iteration in range(1, iterations + 1):
        elapsed = perf_counter() - started
        if elapsed >= time_limit:
            break

        # A small variable-size destroy/repair move helps cross plateaus that
        # cannot be crossed by a single block swap.
        q = rng.choices((1, 2, 3, 4), weights=(48, 30, 16, 6), k=1)[0]
        empty = candidate_set - current
        q = min(q, k, len(empty))
        if q == 0:
            break

        removed = set(rng.sample(tuple(current), q))
        if rng.random() < 0.72:
            path_pool = [cell for cell in current_path[1:-1] if cell in empty]
            additions = _sample_with_fill(path_pool, empty, q, rng)
        else:
            additions = rng.sample(tuple(empty), q)

        proposed = (current - removed) | set(additions)
        proposed_path = shortest_path(instance, proposed)
        if not proposed_path.reachable or proposed_path.distance is None:
            continue
        feasible_moves += 1

        new_distance = proposed_path.distance
        progress = min(1.0, iteration / iterations)
        temperature = 3.0 * (0.05 / 3.0) ** progress
        delta = new_distance - current_distance
        if delta >= 0 or rng.random() < math.exp(delta / temperature):
            current = proposed
            current_distance = new_distance
            current_path = proposed_path.path
            accepted_moves += 1

        if current_distance > best_distance:
            best = set(current)
            best_distance = current_distance
            best_path = current_path
            best_iteration = iteration

        if iteration % restart_every == 0 and best_distance > current_distance:
            # Restart from the global incumbent rather than retaining a long,
            # highly degraded random walk.
            current = set(best)
            current_distance = best_distance
            current_path = best_path

    return SolveResult(
        blocks=tuple(sorted(best)),
        distance=best_distance,
        path=best_path,
        status="heuristic",
        optimal=False,
        message=(
            f"seed={seed}; iterations={iteration if 'iteration' in locals() else 0}; "
            f"best_iteration={best_iteration}; feasible_moves={feasible_moves}; "
            f"accepted_moves={accepted_moves}"
        ),
        solve_time=perf_counter() - started,
        mip_gap=None,
        distance_upper_bound=None,
        explored_nodes=None,
        method="path-aware-annealing",
    )


def _random_feasible_layout(instance: Instance, rng: random.Random) -> tuple[Coord, ...] | None:
    candidates = instance.available_cells
    k = instance.blocks_to_add
    if k == 0:
        path = shortest_path(instance)
        return () if path.reachable else None

    # Uniform restarts are inexpensive for the intended small grids.
    for _ in range(500):
        proposal = tuple(rng.sample(candidates, k))
        if shortest_path(instance, proposal).reachable:
            return proposal

    # If random full placements tend to disconnect the board, insert blocks
    # incrementally while preserving at least one route at every step.
    for _ in range(100):
        order = list(candidates)
        rng.shuffle(order)
        selected: list[Coord] = []
        for cell in order:
            if shortest_path(instance, (*selected, cell)).reachable:
                selected.append(cell)
                if len(selected) == k:
                    return tuple(selected)
    return None


def _sample_with_fill(
    preferred: list[Coord],
    available: set[Coord],
    count: int,
    rng: random.Random,
) -> tuple[Coord, ...]:
    pool = list(dict.fromkeys(preferred))
    rng.shuffle(pool)
    selected = pool[:count]
    if len(selected) < count:
        remaining = list(available - set(selected))
        selected.extend(rng.sample(remaining, count - len(selected)))
    return tuple(selected)
