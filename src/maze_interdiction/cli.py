from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .arithmetic_path import (
    load_arithmetic_board,
    render_arithmetic_board,
    solve_arithmetic_path,
    solve_arithmetic_path_cp_sat,
)
from .core import render_board, shortest_path
from .cp_sat import solve_cp_sat
from .heuristic import solve_anneal
from .io import load_instance, save_solution
from .milp import solve_milp
from .pathcut import solve_pathcut


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="maze-interdiction",
        description="Grid path optimization tools.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    solve = subparsers.add_parser("solve", help="solve a shortest-path interdiction instance")
    solve.add_argument("instance", type=Path)
    solve.add_argument("--method", choices=("potential", "path-cut", "cp-sat", "anneal"), default="potential")
    solve.add_argument("--time-limit", type=float, default=60.0, help="seconds; default: 60")
    solve.add_argument("--mip-gap", type=float, default=0.0, help="relative MIP gap; default: 0 (prove optimality)")
    solve.add_argument("--output", type=Path, default=Path("results/best.json"))
    solve.add_argument("--solver-log", action="store_true", help="show backend search log")
    solve.add_argument("--iterations", type=int, default=100_000, help="annealing proposal limit")
    solve.add_argument("--seed", type=int, default=1, help="random seed for annealing / CP-SAT")
    solve.add_argument("--workers", type=int, default=8, help="CP-SAT worker count")
    solve.add_argument(
        "--blocks-to-add",
        type=int,
        default=None,
        help="override the block count (otherwise read 'left:N' from a text file or JSON)",
    )

    inspect = subparsers.add_parser("inspect", help="inspect a shortest-path interdiction instance")
    inspect.add_argument("instance", type=Path)

    arithmetic = subparsers.add_parser(
        "arithmetic",
        help="maximize sequential arithmetic along a self-avoiding grid path",
    )
    arithmetic_sub = arithmetic.add_subparsers(
        dest="arithmetic_command",
        required=True,
    )
    arithmetic_inspect = arithmetic_sub.add_parser(
        "inspect",
        help="display an arithmetic board",
    )
    arithmetic_inspect.add_argument("instance", type=Path)

    arithmetic_solve = arithmetic_sub.add_parser(
        "solve",
        help="find the maximum-value self-avoiding path",
    )
    arithmetic_solve.add_argument("instance", type=Path)
    arithmetic_solve.add_argument("--method", choices=("branch-bound", "cp-sat"), default="branch-bound")
    arithmetic_solve.add_argument("--time-limit", type=float, default=60.0, help="seconds; default: 60")
    arithmetic_solve.add_argument("--workers", type=int, default=8, help="CP-SAT worker count")
    arithmetic_solve.add_argument("--seed", type=int, default=1)
    arithmetic_solve.add_argument("--solver-log", action="store_true")
    arithmetic_solve.add_argument("--output", type=Path, default=Path("results/arithmetic-best.json"))

    return parser


def _run_arithmetic(args: argparse.Namespace) -> int:
    board = load_arithmetic_board(args.instance)

    if args.arithmetic_command == "inspect":
        print(f"Board: {board.rows} x {board.cols}")
        print("Start: any cell; end: any cell; cells cannot be revisited.")
        print("Initial value: 0")
        print(render_arithmetic_board(board))
        return 0

    solver_function = (
        solve_arithmetic_path
        if args.method == "branch-bound"
        else solve_arithmetic_path_cp_sat
    )
    result = solver_function(
        board,
        time_limit=args.time_limit,
        workers=args.workers,
        random_seed=args.seed,
        log_search=args.solver_log,
    )
    if result.value is None:
        print(f"No solution ({result.status})", file=sys.stderr)
        return 2

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "rows": board.rows,
        "cols": board.cols,
        "value": result.value,
        "path": [list(cell) for cell in result.path],
        "operations": [board.operation(cell).label for cell in result.path],
        "status": result.status,
        "optimal": result.optimal,
        "best_bound": result.best_bound,
        "solve_time_seconds": result.solve_time,
        "explored_nodes": result.explored_nodes,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Best value: {result.value}")
    print(f"Path length: {len(result.path)}")
    print(f"Status: {result.status} (optimal={result.optimal})")
    print(f"Best bound: {result.best_bound:.3f}")
    print(f"Solve time: {result.solve_time:.3f} s")
    if result.explored_nodes:
        print(f"Explored nodes: {result.explored_nodes}")
    print("Operations:")
    print(" -> ".join(board.operation(cell).label for cell in result.path))
    print("Path coordinates (0-based row, col):")
    print(json.dumps([list(cell) for cell in result.path]))
    print(render_arithmetic_board(board, result.path))
    print(f"Saved: {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "arithmetic":
            return _run_arithmetic(args)

        budget_override = args.blocks_to_add if args.command == "solve" else None
        instance = load_instance(args.instance, blocks_to_add=budget_override)
        initial = shortest_path(instance)

        if args.command == "inspect":
            print(f"Instance: {instance.name}")
            print(f"Board: {instance.rows} x {instance.cols}")
            print(f"Fixed blocks: {len(instance.fixed_blocks)}")
            if instance.blocks_to_add is None:
                print("Additional blocks: not specified")
            else:
                print(f"Additional blocks: {instance.blocks_to_add}")
            print(f"Initial shortest distance: {initial.distance}")
            print(render_board(instance, path=initial.path))
            return 0 if initial.reachable else 2

        if instance.blocks_to_add is None:
            raise ValueError(
                "number of blocks to add is not specified; append a line like 'left:14' "
                "to the text file, or pass --blocks-to-add 14"
            )
        if not initial.reachable:
            parser.error("the initial board has no S-G path")

        if args.method == "cp-sat":
            result = solve_cp_sat(
                instance,
                time_limit=args.time_limit,
                workers=args.workers,
                random_seed=args.seed,
                log_search=args.solver_log,
            )
        elif args.method == "anneal":
            result = solve_anneal(
                instance,
                time_limit=args.time_limit,
                iterations=args.iterations,
                seed=args.seed,
            )
        elif args.method == "potential":
            result = solve_milp(
                instance,
                time_limit=args.time_limit,
                mip_rel_gap=args.mip_gap,
                display=args.solver_log,
            )
        else:
            result = solve_pathcut(
                instance,
                time_limit=args.time_limit,
                display=args.solver_log,
            )
        if result.distance is None:
            print(f"No feasible solution ({result.status}): {result.message}", file=sys.stderr)
            return 2

        save_solution(args.output, instance, result)
        print(f"Instance: {instance.name}")
        print(f"Initial distance: {initial.distance}")
        print(f"Best distance: {result.distance}")
        print(f"Method: {result.method}")
        print(f"Status: {result.status} (optimal={result.optimal})")
        if result.cuts_added:
            print(f"Path cuts: {result.cuts_added}")
        print(f"Solve time: {result.solve_time:.3f} s")
        if result.distance_upper_bound is not None:
            print(f"Distance upper bound: {result.distance_upper_bound:.3f}")
        if result.mip_gap is not None:
            print(f"MIP gap: {result.mip_gap:.6g}")
        print("Added blocks (0-based row, col):")
        print(json.dumps([list(cell) for cell in result.blocks]))
        print(render_board(instance, result.blocks, result.path))
        print(f"Saved: {args.output}")
        return 0

    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
