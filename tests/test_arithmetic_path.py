from __future__ import annotations

from pathlib import Path

import pytest

from maze_interdiction.arithmetic_path import (
    ArithmeticBoard,
    Operation,
    evaluate_path,
    load_arithmetic_board,
    solve_arithmetic_path,
    solve_arithmetic_path_cp_sat,
)


def _brute_force_maximum(board: ArithmeticBoard) -> int:
    best: int | None = None

    def visit(cell: tuple[int, int], used: frozenset[tuple[int, int]], value: int) -> None:
        nonlocal best
        value = board.operation(cell).apply(value)
        if best is None or value > best:
            best = value
        for nxt in board.neighbors(cell):
            if nxt not in used:
                visit(nxt, used | {nxt}, value)

    for r in range(board.rows):
        for c in range(board.cols):
            cell = (r, c)
            visit(cell, frozenset({cell}), 0)

    assert best is not None
    return best


def test_load_image_transcription() -> None:
    path = Path(__file__).parents[1] / "instances" / "arithmetic-6x6.txt"
    board = load_arithmetic_board(path)

    assert (board.rows, board.cols) == (6, 6)
    assert board.operation((0, 0)) == Operation("multiply", 2)
    assert board.operation((0, 1)) == Operation("add", 4)
    assert board.operation((0, 2)) == Operation("add", -8)
    assert board.operation((0, 3)) == Operation("multiply", 3)
    assert board.operation((5, 5)) == Operation("add", 6)


def test_evaluate_arithmetic_path_in_order_from_zero() -> None:
    board = ArithmeticBoard(
        ((
            Operation("add", 4),
            Operation("multiply", 2),
            Operation("add", -1),
        ),)
    )
    assert evaluate_path(board, ((0, 0), (0, 1), (0, 2))) == 7


def test_evaluate_path_rejects_revisiting_a_cell() -> None:
    board = ArithmeticBoard(((Operation("add", 1), Operation("add", 2)),))
    with pytest.raises(ValueError, match="twice"):
        evaluate_path(board, ((0, 0), (0, 1), (0, 0)))


def test_evaluate_path_rejects_nonadjacent_steps() -> None:
    board = ArithmeticBoard((
        (Operation("add", 1), Operation("add", 2), Operation("add", 3)),
    ))
    with pytest.raises(ValueError, match="non-adjacent"):
        evaluate_path(board, ((0, 0), (0, 2)))


def test_branch_bound_matches_bruteforce_on_small_arithmetic_board() -> None:
    board = ArithmeticBoard((
        (
            Operation("add", 2),
            Operation("multiply", 2),
            Operation("add", -5),
        ),
        (
            Operation("add", 3),
            Operation("multiply", 3),
            Operation("add", 1),
        ),
    ))

    result = solve_arithmetic_path(board, time_limit=30.0)

    assert result.value == _brute_force_maximum(board)
    assert result.optimal
    assert result.best_bound == result.value
    assert result.explored_nodes > 0
    assert evaluate_path(board, result.path) == result.value
    assert len(set(result.path)) == len(result.path)
    assert all(
        b in board.neighbors(a)
        for a, b in zip(result.path, result.path[1:])
    )



def test_screenshot_board_branch_bound_finds_and_proves_203360() -> None:
    path = Path(__file__).parents[1] / "instances" / "arithmetic-6x6.txt"
    board = load_arithmetic_board(path)

    result = solve_arithmetic_path(board, time_limit=10.0)

    assert result.value == 203360
    assert result.optimal
    assert result.best_bound == 203360
    assert len(result.path) == 33
    assert evaluate_path(board, result.path) == 203360


def test_cp_sat_alternative_matches_bruteforce_on_small_board() -> None:
    pytest.importorskip("ortools")
    board = ArithmeticBoard((
        (
            Operation("add", 2),
            Operation("multiply", 2),
            Operation("add", -5),
        ),
        (
            Operation("add", 3),
            Operation("multiply", 3),
            Operation("add", 1),
        ),
    ))

    result = solve_arithmetic_path_cp_sat(board, time_limit=30.0, workers=1)

    assert result.value == _brute_force_maximum(board)
    assert result.optimal
    assert evaluate_path(board, result.path) == result.value
