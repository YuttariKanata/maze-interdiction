# Benchmarks

Run comparable experiments with:

```powershell
uv run python scripts/benchmark.py examples/demo-9x12.json --time-limit 5 --seeds 1 2 3 4 5
```

Each selected method receives the same wall-clock budget per run. Exact methods run once by default; stochastic methods (`anneal` and `cp-sat`) run once per seed. The report includes the software environment and re-verifies every returned layout with the independent BFS implementation.

A time-limited exact run is not an optimum proof. Compare its best verified distance **and** its upper bound. For stochastic runs, compare best/median/worst distance across seeds, not only the best seed.

## Initial smoke test (not a performance claim)

Synthetic 9 x 12 example, 12 fixed blocks, 14 added blocks, initial distance 19. One run per method, one-second budget, seed 1, 100,000 maximum annealing iterations, using the current local environment (SciPy 1.17.0 / HiGHS 1.8.0):

| Method | Best verified distance | Upper bound | Status |
|---|---:|---:|---|
| Potential + flow MILP | 29 | 95 | Time limit |
| Path-cut MILP | 19 | 95 | Time limit; 29 path cuts |
| Path-aware annealing | 43 | — | Heuristic |

This is only a smoke test on a synthetic board, not the user's actual instance and not a statistically meaningful benchmark. It suggests that the current annealer is a useful source of incumbents, while the two MILP formulations need stronger bounds or more time. CP-SAT was not included because OR-Tools was not installed in that local environment.
