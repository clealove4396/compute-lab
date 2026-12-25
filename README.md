# compute-lab

Optimization and backtest workloads, run in CI on GitHub Actions
(public repo, standard runners) because the dev box is 1.5 cores.

## logicpot/ — graph partition optimization

`instance.json` is the 2026-12-25 LogicPot daily puzzle: 700 vertices,
10 groups, capacity 72/group, minimize weighted intra-group edges
(lower is better; baseline 1961, keeper 719.34).

`solver.cpp` is a C++ metaheuristic suite (heat-bath annealing, focused
tabu, WalkSAT-style, memetic GPX crossover, SA cycles):

```
g++ -O3 -march=native -o solver logicpot/solver.cpp
./solver hbf 600 12345 results/best.txt random   # mode seconds seed out init
python3 logicpot/verify.py results/best.txt
```

Modes: `hbf`, `hb`, `ftabu`, `walk`, `memetic`, `sacycle`, `poolmem`.
`INSTANCE_PATH` env overrides the instance location.

CI: `.github/workflows/logicpot.yml` — 8 matrix shards × 2 chains
(one per runner core), best solutions uploaded as artifacts.
Dispatch manually with a `seconds` budget (default 600s/chain).

## sharpe/ — strategy overlay backtest

`sim.py` is a self-written synthetic simulator (8 assets, regime-switching
vol, OU deviation, venue+impact costs) screening two overlays on a proxy
momentum book: A = cost-aware no-trade band, B = EWMA-vol gross scaling.
Not affiliated with make.fun; no external code or data.

```
SEED=20261225 PATHS=160 python3 sharpe/sim.py
```

CI: `.github/workflows/sharpe.yml` — 4 seeds in parallel, results as
artifacts. Dispatch manually with a `paths` count.
