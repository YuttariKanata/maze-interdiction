from itertools import combinations
from pathlib import Path

import pytest

from maze_interdiction.core import Instance, shortest_path
from maze_interdiction.heuristic import solve_anneal
from maze_interdiction.io import load_instance
from maze_interdiction.milp import solve_milp
from maze_interdiction.pathcut import solve_pathcut


def test_open_grid_distance_counts_moves() -> None:
    instance = Instance(3, 4, (0, 0), (2, 3), frozenset(), 0)
    result = shortest_path(instance)
    assert result.distance == 5
    assert result.path[0] == instance.start
    assert result.path[-1] == instance.goal
    assert len(result.path) == result.distance + 1


def test_bfs_respects_fixed_and_added_blocks() -> None:
    instance = Instance(3, 3, (1, 0), (1, 2), frozenset({(1, 1)}), 0)
    result = shortest_path(instance)
    assert result.distance == 4
    assert (1, 1) not in result.path


def test_unreachable_is_explicit() -> None:
    instance = Instance(
        3, 3, (1, 0), (1, 2),
        frozenset({(0, 1), (1, 1), (2, 1)}), 0,
    )
    result = shortest_path(instance)
    assert not result.reachable
    assert result.distance is None
    assert result.path == ()


def test_instance_rejects_blocked_endpoint() -> None:
    with pytest.raises(ValueError, match="cannot be fixed blocks"):
        Instance(2, 2, (0, 0), (1, 1), frozenset({(0, 0)}), 0)


def test_load_plain_text_maze_without_budget(tmp_path) -> None:
    path = tmp_path / "board.txt"
    path.write_text("S..#\n...G\n", encoding="utf-8")

    instance = load_instance(path)
    assert (instance.rows, instance.cols) == (2, 4)
    assert instance.start == (0, 0)
    assert instance.goal == (1, 3)
    assert instance.fixed_blocks == frozenset({(0, 3)})
    assert instance.blocks_to_add is None
    assert shortest_path(instance).distance == 4


def test_load_plain_text_maze_with_left_line(tmp_path) -> None:
    path = tmp_path / "board.txt"
    path.write_text("S..#\n...G\n\nleft: 2\n", encoding="utf-8")

    instance = load_instance(path)
    assert instance.blocks_to_add == 2


def test_text_maze_budget_can_be_overridden(tmp_path) -> None:
    path = tmp_path / "board.txt"
    path.write_text("S..#\n...G\nleft: 2\n", encoding="utf-8")

    instance = load_instance(path, blocks_to_add=1)
    assert instance.blocks_to_add == 1


def test_text_maze_rejects_missing_or_duplicate_endpoints(tmp_path) -> None:
    path = tmp_path / "board.txt"
    path.write_text("S...\n....\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one G"):
        load_instance(path)



def test_second_supplied_board_is_loaded_from_text_file() -> None:
    path = Path(__file__).parents[1] / "instances" / "problem-2.txt"
    instance = load_instance(path)

    assert (instance.rows, instance.cols) == (12, 9)
    assert instance.start == (0, 5)
    assert instance.goal == (11, 0)
    assert len(instance.fixed_blocks) == 12
    assert instance.blocks_to_add is None
    assert shortest_path(instance).distance == 16


def test_milp_matches_bruteforce_on_small_board() -> None:
    instance = Instance(
        rows=3,
        cols=4,
        start=(1, 0),
        goal=(1, 3),
        fixed_blocks=frozenset({(0, 1), (2, 2)}),
        blocks_to_add=2,
    )
    feasible_distances = [
        path.distance
        for blocks in combinations(instance.available_cells, instance.blocks_to_add)
        if (path := shortest_path(instance, blocks)).reachable
    ]
    assert feasible_distances

    result = solve_milp(instance, time_limit=30.0)
    assert result.status == "optimal"
    assert result.optimal
    assert len(result.blocks) == 2
    assert result.distance == max(feasible_distances)
    assert shortest_path(instance, result.blocks).distance == result.distance


def test_milp_rejects_nonpositive_time_limit() -> None:
    instance = Instance(2, 2, (0, 0), (1, 1), frozenset(), 0)
    with pytest.raises(ValueError, match="time_limit"):
        solve_milp(instance, time_limit=0)


def test_pathcut_matches_bruteforce_on_small_board() -> None:
    instance = Instance(
        rows=3,
        cols=4,
        start=(1, 0),
        goal=(1, 3),
        fixed_blocks=frozenset({(0, 1), (2, 2)}),
        blocks_to_add=2,
    )
    feasible_distances = [
        path.distance
        for blocks in combinations(instance.available_cells, instance.blocks_to_add)
        if (path := shortest_path(instance, blocks)).reachable
    ]
    result = solve_pathcut(instance, time_limit=30.0)
    assert result.optimal
    assert result.distance == max(feasible_distances)
    assert len(result.blocks) == instance.blocks_to_add
    assert result.cuts_added > 0


def test_cp_sat_matches_bruteforce_when_installed() -> None:
    pytest.importorskip("ortools")
    from maze_interdiction.cp_sat import solve_cp_sat

    instance = Instance(
        rows=3,
        cols=4,
        start=(1, 0),
        goal=(1, 3),
        fixed_blocks=frozenset({(0, 1), (2, 2)}),
        blocks_to_add=2,
    )
    feasible_distances = [
        path.distance
        for blocks in combinations(instance.available_cells, instance.blocks_to_add)
        if (path := shortest_path(instance, blocks)).reachable
    ]
    result = solve_cp_sat(instance, time_limit=30.0, workers=1)
    assert result.optimal
    assert result.distance == max(feasible_distances)


def test_annealing_returns_exactly_k_reachable_blocks() -> None:
    instance = Instance(
        rows=4,
        cols=5,
        start=(0, 0),
        goal=(3, 4),
        fixed_blocks=frozenset({(1, 1), (2, 3)}),
        blocks_to_add=3,
    )
    result = solve_anneal(instance, time_limit=0.1, iterations=500, seed=7)
    assert result.distance is not None
    assert not result.optimal
    assert len(result.blocks) == 3
    assert shortest_path(instance, result.blocks).distance == result.distance


def test_pathcut_reports_infeasible_when_all_free_cells_must_be_blocked() -> None:
    instance = Instance(3, 3, (1, 0), (1, 2), frozenset(), 7)
    result = solve_pathcut(instance, time_limit=10.0)
    assert result.status == "infeasible"
    assert result.distance is None
