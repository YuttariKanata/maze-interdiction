# Solver and algorithm assessment

This document compares plausible approaches for the current problem: a four-neighbour rectangular grid, fixed blocked cells, one start and one goal, and exactly `K` additional vertex deletions. Every candidate layout is evaluated by the exact shortest-path distance, with disconnected layouts rejected.

## Summary

| Approach | Exact? | Fit for this problem | Priority |
|---|---:|---|---:|
| MILP: shortest-path potentials + reachability flow | Yes | Direct linear formulation; compact binary part | 1 |
| MILP: path-cut / branch-and-cut | Yes when separation terminates | Strong alternative that avoids potential big-M constraints | 2 |
| CP-SAT | Yes when proven optimal | Natural Boolean/integer model; independent solver family | 3 |
| SCIP | Yes when proven optimal | Strong alternative MILP/constraint-integer backend | 3 |
| Path-aware simulated annealing | No | Fast feasible incumbents; BFS-scored block swaps | 4 |
| Custom destroy-and-repair LNS | No | Promising for larger multi-block moves | 5 |
| QUBO++ Easy / ABS3 | No | Worth benchmarking as an experimental heuristic | 6 |
| QUBO++ Exhaustive | Yes if complete | Not realistic for roughly 90 block bits | Not suitable here |
| Quantum annealing hardware | Depends on backend | Requires encoding and hardware-specific embedding; no demonstrated advantage here | Later, if at all |

## 1. Potential + flow MILP

This is the implemented baseline. It combines:

- binary block variables `x[v]`;
- shortest-path dual potentials `p[v]`;
- a unit flow from `s` to `t`, restricted to unblocked vertices.

The potential objective is exactly the shortest-path distance for any fixed feasible block layout. The flow constraints ensure that at least one route survives. The formulation has one binary variable per candidate cell; potentials and flow can be continuous.

The main concern is the big-M relaxation. Here it is not chosen arbitrarily: with `0 <= p[v] <= |V|-1`, `M=|V|-2` is sufficient. This is a relatively tight, graph-size-derived bound. Still, the LP relaxation may be weaker than a path-cut master, so a comparison is warranted.

## 2. Path-cut MILP / branch-and-cut

This is implemented as an alternative exact formulation. Introduce an integer variable `D` and maximize it. For every start-goal path `P` of length `L`, impose

\[
D \le L + M\sum_{v\in P\cap C}x_v.
\]

If `P` is left open, its block sum is zero and `D` cannot exceed its length. If at least one eligible vertex on `P` is blocked, the constraint is relaxed. `M = |V|-1` is sufficient because no simple path has more than `|V|-1` edges and `D` has the same upper bound. A unit flow is included to enforce reachability.

The full path family is exponential, so the solver starts with a restricted master containing no path cuts. After each master solve, BFS finds the shortest path in the proposed board. If its length is below the current `D`, that path gives a violated cut; add it and solve again. If the restricted master is optimal and its candidate `D` is no larger than the BFS distance, the candidate satisfies every path constraint, including all undiscovered paths. It is then a globally optimal solution of the full model.

Advantages: no potential variables and no shortest-path big-M constraints. Disadvantages: repeated MILP solves and potentially many path cuts. It is an important exact alternative, but no performance winner should be declared until both formulations are benchmarked on the actual board and a suite of generated instances.

## 3. CP-SAT

The potential/flow formulation can be expressed with integer potentials `p[v]`, Boolean block choices, and Boolean directed flow arcs. The key difference is that the edge inequality is conditional: `p[v] - p[u] <= 1` is enforced only when both endpoints are open. This avoids a big-M relaxation. Flow conservation with unit integral flow preserves reachability.

CP-SAT is attractive as an independent exact backend and may benefit from SAT propagation on the Boolean structure. It is not inherently superior to HiGHS for a model with a strong linear relaxation. The benchmark should compare proof time, incumbent quality, upper bounds, and memory—not just whether a feasible solution appears quickly. The backend is implemented behind the optional `cp-sat` extra but has not yet been run in the local validation environment.

Official documentation: https://developers.google.com/optimization/cp/cp_solver

## 4. Alternative MILP backends

HiGHS is the first backend because it is open-source, has a direct SciPy interface, and solves the linear mixed-integer formulation without an additional modeling layer. SCIP is a good independent comparison, especially if the path-cut formulation becomes the main model. JuMP + HiGHS or JuMP + SCIP is also a sensible Julia implementation if a Julia-first workflow becomes preferable.

Useful references:

- SciPy `milp`: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html
- HiGHS: https://highs.dev/
- JuMP: https://jump.dev/JuMP.jl/stable/
- SCIP: https://www.scipopt.org/

## 5. QUBO++ and annealing

QUBO++ is worth a controlled experiment, but it should not be the first implementation. The primary mathematical formulation is already linear apart from binary block choices; MILP/CP-SAT solvers consume it directly. Converting the model to a pure QUBO generally requires encoding integer/continuous auxiliary quantities and constraints, which can increase variable count and coefficient ranges.

QUBO++'s documented `cons()` abstraction is more convenient than manually inventing every penalty polynomial. Its Easy Solver and ABS3 Solver are heuristics, while its Exhaustive Solver is only practical for comparatively small binary models (the documentation gives roughly 30–40 binary variables as a practical scale). This instance has around ninety candidate-cell decisions before any auxiliary encoding, so exhaustive QUBO search is not a realistic route. Its external MILP/CP-SAT integrations can be tested later, but at that point the direct solver interface is the cleaner baseline.

References:

- QUBO++ overview: https://qubo-plus.github.io/en/
- Native constraints: https://qubo-plus.github.io/en/CONSTRAINTS
- Solver comparison and exhaustive-search scale: https://qubo-plus.github.io/en/python/SOLVE

## 6. Custom heuristics

A path-aware simulated-annealing baseline is implemented. It swaps one to four blocks, usually proposing new blocks on the current shortest path, accepts uphill moves deterministically and downhill moves according to a cooling schedule, and preserves the best BFS-verified incumbent. It is deliberately simple and should be treated as a starting point rather than a tuned final heuristic.

A stronger heuristic should never replace BFS as the objective evaluator. Candidate moves can be:

- swap one selected block with one unselected cell;
- move a small cluster of blocks;
- remove a subset of blocks and reinsert them with a greedy repair;
- destroy and repair around the current shortest path or a minimum vertex cut in the shortest-path DAG.

Use multiple seeded restarts, preserve the best feasible incumbent, and periodically compare to the exact MILP. A simple greedy move can fail because several blocks may need to be placed together before the shortest distance changes. LNS is therefore more promising than only single-cell greedy placement.

The best hybrid is likely: obtain a good feasible layout quickly with LNS, give it to an exact solver as a MIP start if the backend supports it, then use the solver's upper bound to measure the remaining optimality gap. SciPy's high-level `milp` wrapper does not currently expose a generic incumbent-start parameter, so a lower-level HiGHS or another modeling interface may be needed for warm starts. The current benchmark runner measures each method under the same per-run wall-clock budget; use multiple seeds for stochastic methods.

## Benchmark protocol

The runnable benchmark driver is `scripts/benchmark.py`; its current smoke-test record is described in `benchmarks/README.md`.

All solvers must use the same input instances and the same independent BFS verifier. Record:

- best verified shortest distance;
- whether optimality was proven;
- best bound and relative gap;
- wall-clock time and peak memory;
- number of solver nodes / path cuts / heuristic evaluations;
- random seed and software versions.

Run multiple seeds for stochastic methods. For exact methods, report both time-to-first-incumbent and time-to-proof. Do not compare only a heuristic's best result against an exact solver's first feasible result.
