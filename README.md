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

## Plain-text maze input

You can enter a maze directly in a `.txt` file. Use one row per line and only these characters:

- `.`: open cell
- `#`: fixed block
- `S`: start (exactly one)
- `G`: goal (exactly one)

All rows must have the same width. Add the block budget as a final line such as `left:14`. If it is omitted, `inspect` still works; supply the budget to `solve` with `--blocks-to-add 14`.

Example:

    .....S..#
    #.#.....#
    ....#....
    .........
    .....#...
    ........#
    ..#......
    .#.......
    .....#...
    ..#......
    ......#..
    G........
    left:14

Then run:

    uv run maze-interdiction inspect instances/problem.txt
    uv run maze-interdiction solve instances/problem.txt --method anneal --time-limit 60
    uv run maze-interdiction solve instances/problem.txt --method cp-sat --time-limit 60

The file's `left:N` value is used automatically. The CLI option `--blocks-to-add N` overrides it.

## Mathematical model

Let G=(V,E) be the grid graph after fixed blocks are removed, C the cells eligible for new blocks, s the start, t the goal, and K the number of blocks to add. The task is

    maximize d_(G-B)(s,t)
    subject to B subset C, |B| = K, and t remains reachable from s.

Distances count moves (edges), not visited cells. Coordinates in JSON are zero-based [row, col] pairs.

See docs/approaches.md for the solver comparison, formulations, assumptions, and limitations. See benchmarks/README.md for the reproducible comparison protocol.

## Current implementation

- Exact BFS shortest-path evaluator and independent solution verifier.
- JSON and plain-text board input.
- Potential-dual plus reachability-flow MILP.
- Iterative path-cut MILP.
- Optional CP-SAT formulation with conditional edge constraints.
- Path-aware simulated annealing using exact BFS for every candidate.
- Common benchmark runner and small-instance brute-force tests.

QUBO++ is deliberately an experimental comparison target, not the initial production solver: the natural MILP/CP-SAT formulations already express the constraints directly. A pure QUBO conversion would introduce encoding and penalty overhead.

## Important distinction

A solver status of optimal means an optimum was proved. A time-limited solver result is only a feasible incumbent unless its bound closes the gap. A heuristic result never proves optimality. Never trust an objective value without re-evaluating its block layout with BFS.

The actual board coordinates have not yet been supplied; replace the synthetic example with the real instance before interpreting any score.

## Arithmetic path game

The same repository also supports a different grid game: start at any cell, follow an orthogonal self-avoiding path, and apply each visited tile's operation to an accumulator initially equal to zero. The path may stop at any cell and does not need to cover the board.

Use whitespace-separated operation tokens. For example, `+4` and `-8` add to the accumulator, while `*2` or `×2` multiply it. The screenshot transcription is in `instances/arithmetic-6x6.txt`.

Inspect the board:

    uv run maze-interdiction arithmetic inspect instances/arithmetic-6x6.txt

Find the maximum-value path with the exact branch-and-bound solver:

    uv run maze-interdiction arithmetic solve instances/arithmetic-6x6.txt --time-limit 60

The branch-and-bound solver uses a reachable-component upper bound and a dominance rule to prove optimality on supported boards. It requires multiplication factors >= 1. The optional CP-SAT formulation remains available for other factors:

    uv run maze-interdiction arithmetic solve instances/arithmetic-6x6.txt --method cp-sat --time-limit 60

The result includes the ordered operations, the path coordinates, the value, and whether optimality was proved. The route is checked by independently evaluating the operations in order.
