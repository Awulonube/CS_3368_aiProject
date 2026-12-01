# TrekTech model comparison

Campus graph: 3,275 nodes, 9,840 edges. 100 routes (seed 42, at least 200 m apart). Stride 0.76 m. Runtimes are the fastest of 3 runs (shortest routes) or a single run (step goals).

## Shortest routes (baseline: NetworkX)

| Model | Optimal routes | Mean extra length | Mean nodes expanded | Median nodes expanded | Mean max frontier | Mean runtime (ms) |
|---|---|---|---|---|---|---|
| Dijkstra | 100/100 | 0.00% | 1,666 | 1,678 | 97 | 4.905 |
| Bidirectional Dijkstra | 100/100 | 0.00% | 1,057 | 994 | 121 | 3.753 |
| A* (w=1.0) | 100/100 | 0.00% | 511 | 347 | 87 | 1.970 |
| Weighted A* (w=1.2) | 52/100 | 0.59% | 383 | 230 | 95 | 1.463 |
| Weighted A* (w=1.5) | 18/100 | 2.39% | 247 | 88 | 79 | 0.896 |
| Weighted A* (w=2.0) | 10/100 | 5.34% | 243 | 70 | 64 | 0.843 |
| Weighted A* (w=3.0) | 6/100 | 8.65% | 81 | 58 | 55 | 0.325 |

## Step goals

Each route's step goal is 1.25x-2.5x the steps of its shortest route.

| Model | Routes found | Mean abs. step error | Median abs. step error | Worst abs. step error | Within 5% | Mean repeated walking (m) | Mean nodes expanded | Mean runtime (ms) |
|---|---|---|---|---|---|---|---|---|
| Via-point | 100/100 | 0.39% | 0.12% | 8.00% | 98/100 | 89.1 | 6,550 | 23.42 |
| Step A* exact (w=1.5) | 100/100 | 1.21% | 0.72% | 6.21% | 98/100 | 0.0 | 3,460 | 11.17 |
| Step A* exact (w=2.0) | 100/100 | 1.84% | 0.98% | 21.05% | 94/100 | 0.0 | 3,469 | 11.14 |
| Step A* straight (w=1.5) | 98/100 | 10.98% | 10.55% | 22.62% | 14/98 | 46.0 | 9,700 | 61.45 |
