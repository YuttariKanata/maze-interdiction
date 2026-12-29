# maze-interdiction

Exact and heuristic optimization for **vertex shortest-path interdiction on rectangular grids**.

Given a four-neighbour grid, fixed blocked cells, a start and goal, and an exact budget of additional blocks, choose the new blocks to maximize the remaining shortest-path distance while keeping the goal reachable.

The included 9 x 12 instance is synthetic. It is not the user's real board.

## Quick start

Python 3.12+ and uv are recommended.

    uv sync --extra dev
    uv run maze-interdiction inspect examples/demo-9x12.json
    uv run maze-interdiction solve examples/demo-9x12.json --method anneal --time-limit 10
    uv run pytest

Install the optional CP-SAT backend with:

    uv sync --extra dev --extra cp-sat

Available methods are potential (HiGHS MILP), path-cut (HiGHS MILP), cp-sat (OR-Tools CP-SAT), and anneal (path-aware simulated annealing). Results are independently checked by BFS before being saved.

## Mathematical model

Let G=(V,E) be the grid graph after fixed blocks are removed, C the cells eligible for new blocks, s the start, t the goal, and K the number of blocks to add. The task is

    maximize d_(G-B)(s,t)
    subject to B subset C, |B| = K, and t remains reachable from s.

Distances count moves (edges). Coordinates in JSON are zero-based [row, col] pairs.

See docs/approaches.md for the solver comparison, formulations, assumptions, and limitations. See benchmarks/README.md for the reproducible comparison protocol.

## Current implementation

- Exact BFS shortest-path evaluator and independent solution verifier.
- Potential-dual plus reachability-flow MILP.
- Iterative path-cut MILP.
- Optional CP-SAT formulation with conditional edge constraints.
- Path-aware simulated annealing using exact BFS for every candidate.
- Common benchmark runner and small-instance brute-force tests.

QUBO++ is deliberately an experimental comparison target, not the initial production solver: the natural MILP/CP-SAT formulations already express the constraints directly. A pure QUBO conversion would introduce encoding and penalty overhead.

## Important distinction

A solver status of optimal means an optimum was proved. A time-limited solver result is only a feasible incumbent unless its bound closes the gap. A heuristic result never proves optimality. Never trust an objective value without re-evaluating its block layout with BFS.

The actual board coordinates have not yet been supplied; replace the synthetic example with the real instance before interpreting any score.
