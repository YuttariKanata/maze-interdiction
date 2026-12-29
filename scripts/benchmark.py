from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import scipy

from maze_interdiction.core import shortest_path
from maze_interdiction.cp_sat import solve_cp_sat
from maze_interdiction.heuristic import solve_anneal
from maze_interdiction.io import load_instance
from maze_interdiction.milp import solve_milp
from maze_interdiction.pathcut import solve_pathcut


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run comparable solver experiments on one instance."
    )
    parser.add_argument("instance", type=Path)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("potential", "path-cut", "cp-sat", "anneal"),
        default=("potential", "path-cut", "anneal"),
    )
    parser.add_argument("--time-limit", type=float, default=5.0)
    parser.add_argument("--iterations", type=int, default=100_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=(1, 2, 3))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("results/benchmark.json"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.time_limit <= 0 or args.iterations < 1 or args.workers < 1:
        raise SystemExit("time-limit, iterations, and workers must be positive")

    instance = load_instance(args.instance)
    rows: list[dict[str, object]] = []

    for method in args.methods:
        seeds = args.seeds if method in ("anneal", "cp-sat") else (args.seeds[0],)
        for seed in seeds:
            try:
                if method == "potential":
                    result = solve_milp(instance, time_limit=args.time_limit)
                elif method == "path-cut":
                    result = solve_pathcut(instance, time_limit=args.time_limit)
                elif method == "cp-sat":
                    result = solve_cp_sat(
                        instance,
                        time_limit=args.time_limit,
                        workers=args.workers,
                        random_seed=seed,
                    )
                else:
                    result = solve_anneal(
                        instance,
                        time_limit=args.time_limit,
                        iterations=args.iterations,
                        seed=seed,
                    )
            except RuntimeError as error:
                rows.append({"method": method, "seed": seed, "error": str(error)})
                continue

            row = asdict(result)
            row["seed"] = seed if method in ("anneal", "cp-sat") else None
            row["verified_distance"] = None
            if result.distance is not None:
                measured = shortest_path(instance, result.blocks)
                if measured.distance != result.distance:
                    raise RuntimeError(f"{method} returned a distance inconsistent with BFS")
                if len(result.blocks) != instance.blocks_to_add:
                    raise RuntimeError(f"{method} returned the wrong number of blocks")
                row["verified_distance"] = measured.distance
            rows.append(row)
            print(
                f"{method:10s} seed={seed:<4d} distance={result.distance!s:<5s} "
                f"optimal={str(result.optimal):5s} time={result.solve_time:.2f}s"
            )

    try:
        import ortools
        ortools_version: str | None = ortools.__version__
    except ImportError:
        ortools_version = None

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "instance": str(args.instance),
        "instance_name": instance.name,
        "rows": instance.rows,
        "cols": instance.cols,
        "fixed_block_count": len(instance.fixed_blocks),
        "blocks_to_add": instance.blocks_to_add,
        "initial_distance": shortest_path(instance).distance,
        "time_limit_seconds_per_run": args.time_limit,
        "iterations_per_anneal_run": args.iterations,
        "seeds": list(args.seeds),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "scipy": scipy.__version__,
            "ortools": ortools_version,
        },
        "runs": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved benchmark report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
