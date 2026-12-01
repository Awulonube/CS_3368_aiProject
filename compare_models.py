"""Compare every TrekTech model on the same seeded campus routes.

Part 1, shortest routes: Dijkstra, Bidirectional Dijkstra, A* and
Weighted A* (several weights), checked against the NetworkX baseline.

Part 2, step goals: the via-point search and the step-goal Weighted A*
variants, each asked for a walk of a given number of steps.

Outputs (in results/):
    shortest_routes.csv   one row per (route, model)
    step_goals.csv        one row per (route, model)
    summary.md            mean/median tables for the report
    *.png                 charts for the report

Usage (from the repository root):
    python3 compare_models.py                 # 100 routes, seed 42
    python3 compare_models.py --pairs 200 --seed 7
"""

import argparse
import csv
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "emmanuel"))
sys.path.insert(0, str(ROOT / "ebun"))

from common import (  # noqa: E402
    DEFAULT_STRIDE_M,
    distance_to_steps,
    load_campus_graph,
    path_length_m,
    repeated_length_m,
    steps_to_distance,
)
from emmanuel import bidirectional_dijkstra, dijkstra, dijkstra_all, step_goal_via_point  # noqa: E402
from ebun import step_goal_a_star, weighted_a_star  # noqa: E402


SHORTEST_MODELS = [
    ("Dijkstra", lambda G, s, t: dijkstra(G, s, t)),
    ("Bidirectional Dijkstra", lambda G, s, t: bidirectional_dijkstra(G, s, t)),
    ("A* (w=1.0)", lambda G, s, t: weighted_a_star(G, s, t, weight=1.0)),
    ("Weighted A* (w=1.2)", lambda G, s, t: weighted_a_star(G, s, t, weight=1.2)),
    ("Weighted A* (w=1.5)", lambda G, s, t: weighted_a_star(G, s, t, weight=1.5)),
    ("Weighted A* (w=2.0)", lambda G, s, t: weighted_a_star(G, s, t, weight=2.0)),
    ("Weighted A* (w=3.0)", lambda G, s, t: weighted_a_star(G, s, t, weight=3.0)),
]
A_STAR_WEIGHTS = [1.0, 1.2, 1.5, 2.0, 3.0]

STEP_MODELS = [
    ("Via-point", lambda G, s, t, m: step_goal_via_point(G, s, t, m)),
    ("Step A* exact (w=1.5)", lambda G, s, t, m: step_goal_a_star(G, s, t, m, weight=1.5)),
    ("Step A* exact (w=2.0)", lambda G, s, t, m: step_goal_a_star(G, s, t, m, weight=2.0)),
    ("Step A* straight (w=1.5)", lambda G, s, t, m: step_goal_a_star(
        G, s, t, m, weight=1.5, heuristic="straight")),
]


# Route selection

def choose_routes(G, n_pairs, seed, min_distance_m, stride_m):
    """Seeded random (start, goal) pairs at least min_distance_m apart,
    each with a step goal 1.25x-2.5x the shortest route's steps."""
    rng = random.Random(seed)
    nodes = list(G.nodes)
    routes, seen = [], set()
    attempts = 0
    while len(routes) < n_pairs and attempts < n_pairs * 50:
        attempts += 1
        start, goal = rng.sample(nodes, 2)
        if (start, goal) in seen:
            continue
        seen.add((start, goal))
        # Shortest distance from one full Dijkstra (also the NetworkX check later)
        shortest = dijkstra(G, start, goal).distance_m
        if shortest is None or shortest < min_distance_m:
            continue
        shortest_steps = distance_to_steps(shortest, stride_m)
        step_goal = round(shortest_steps * rng.uniform(1.25, 2.5), -1)
        routes.append((len(routes) + 1, start, goal, shortest, step_goal))
    return routes


def timed(fn, repeats):
    """Run fn `repeats` times; keep the result with the fastest runtime
    (all runs are identical apart from timing noise)."""
    best = None
    for _ in range(repeats):
        result = fn()
        if best is None or result.runtime_s < best.runtime_s:
            best = result
    return best


# Running the experiments

def run_shortest(G, routes, repeats):
    import networkx as nx

    rows = []
    for route_id, start, goal, _, _ in routes:
        baseline = nx.shortest_path_length(G, start, goal, weight="length")
        for name, fn in SHORTEST_MODELS:
            r = timed(lambda: fn(G, start, goal), repeats)
            found = r.path is not None
            rows.append({
                "route_id": route_id,
                "start": start,
                "goal": goal,
                "model": name,
                "found": found,
                "distance_m": round(r.distance_m, 3) if found else "",
                "networkx_m": round(baseline, 3),
                "extra_pct": round(100 * (r.distance_m - baseline) / baseline, 4) if found else "",
                "optimal": found and abs(r.distance_m - baseline) < 1e-6,
                "path_ok": found and abs(path_length_m(G, r.path) - r.distance_m) < 1e-6,
                "runtime_ms": round(r.runtime_s * 1000, 4),
                "nodes_expanded": r.nodes_expanded,
                "nodes_generated": r.nodes_generated,
                "max_frontier": r.max_frontier,
            })
    return rows


def run_step_goals(G, routes, stride_m):
    rows = []
    for route_id, start, goal, shortest, step_goal in routes:
        target_m = steps_to_distance(step_goal, stride_m)
        for name, fn in STEP_MODELS:
            r = fn(G, start, goal, target_m)
            found = r.path is not None
            row = {
                "route_id": route_id,
                "start": start,
                "goal": goal,
                "model": name,
                "step_goal": step_goal,
                "shortest_steps": round(distance_to_steps(shortest, stride_m), 1),
                "found": found,
                "steps": "",
                "step_error": "",
                "step_error_pct": "",
                "abs_error_pct": "",
                "distance_m": "",
                "repeated_m": "",
                "runtime_ms": round(r.runtime_s * 1000, 4),
                "nodes_expanded": r.nodes_expanded,
                "max_frontier": r.max_frontier,
            }
            if found:
                steps = distance_to_steps(r.distance_m, stride_m)
                error_pct = 100 * (steps - step_goal) / step_goal
                row.update({
                    "steps": round(steps, 1),
                    "step_error": round(steps - step_goal, 1),
                    "step_error_pct": round(error_pct, 4),
                    "abs_error_pct": round(abs(error_pct), 4),
                    "distance_m": round(r.distance_m, 3),
                    "repeated_m": round(repeated_length_m(G, r.path), 3),
                })
            rows.append(row)
    return rows


# Summaries

def numbers(rows, model, field):
    return [float(r[field]) for r in rows if r["model"] == model and r[field] != ""]


def summarize(rows, models, fields):
    """{model: {field: (mean, median)}} plus found/optimal counts."""
    summary = {}
    for model in models:
        entry = {}
        model_rows = [r for r in rows if r["model"] == model]
        entry["n"] = len(model_rows)
        entry["found"] = sum(1 for r in model_rows if r["found"])
        if "optimal" in model_rows[0]:
            entry["optimal"] = sum(1 for r in model_rows if r["optimal"])
        for field in fields:
            values = numbers(rows, model, field)
            entry[field] = (statistics.mean(values), statistics.median(values)) if values else (None, None)
            if field == "abs_error_pct" and values:
                entry["max_abs_error_pct"] = max(values)
                entry["within_5pct"] = sum(1 for v in values if v <= 5)
        summary[model] = entry
    return summary


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits=2):
    return "-" if value is None else f"{value:,.{digits}f}"


def write_summary(path, args, routes, shortest_summary, step_summary, graph_size):
    lines = [
        "# TrekTech model comparison",
        "",
        f"Campus graph: {graph_size[0]:,} nodes, {graph_size[1]:,} edges. "
        f"{len(routes)} routes (seed {args.seed}, at least {args.min_distance:.0f} m apart). "
        f"Stride {args.stride:.2f} m. Runtimes are the fastest of {args.repeats} runs "
        f"(shortest routes) or a single run (step goals).",
        "",
        "## Shortest routes (baseline: NetworkX)",
        "",
        "| Model | Optimal routes | Mean extra length | Mean nodes expanded | Median nodes expanded | Mean max frontier | Mean runtime (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for model, s in shortest_summary.items():
        lines.append(
            f"| {model} | {s['optimal']}/{s['n']} | {fmt(s['extra_pct'][0])}% | "
            f"{fmt(s['nodes_expanded'][0], 0)} | {fmt(s['nodes_expanded'][1], 0)} | "
            f"{fmt(s['max_frontier'][0], 0)} | {fmt(s['runtime_ms'][0], 3)} |"
        )
    lines += [
        "",
        "## Step goals",
        "",
        "Each route's step goal is 1.25x-2.5x the steps of its shortest route.",
        "",
        "| Model | Routes found | Mean abs. step error | Median abs. step error | Worst abs. step error | Within 5% | Mean repeated walking (m) | Mean nodes expanded | Mean runtime (ms) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for model, s in step_summary.items():
        lines.append(
            f"| {model} | {s['found']}/{s['n']} | {fmt(s['abs_error_pct'][0])}% | "
            f"{fmt(s['abs_error_pct'][1])}% | {fmt(s.get('max_abs_error_pct'))}% | "
            f"{s.get('within_5pct', 0)}/{s['found']} | {fmt(s['repeated_m'][0], 1)} | "
            f"{fmt(s['nodes_expanded'][0], 0)} | {fmt(s['runtime_ms'][0], 2)} |"
        )
    Path(path).write_text("\n".join(lines) + "\n")
    return "\n".join(lines)


# Charts

BLUE = "#257de0"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def _style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_2)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.set_axisbelow(True)


def _hbar(ax, labels, values, value_fmt):
    y = range(len(labels))
    ax.barh(y, values, height=0.55, color=BLUE)
    ax.set_yticks(list(y), labels, color=TEXT)
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    top = max(values) if values else 1
    for i, v in enumerate(values):
        ax.text(v + top * 0.01, i, value_fmt(v), va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, top * 1.15)


def make_charts(out_dir, shortest_rows, step_rows, shortest_summary, step_summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "font.family": "sans-serif"})
    files = []

    # 1. Nodes expanded per shortest-route model
    labels = list(shortest_summary)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _hbar(ax, labels, [shortest_summary[m]["nodes_expanded"][0] for m in labels],
          lambda v: f"{v:,.0f}")
    _style(ax, "Mean nodes expanded per route (shortest route)", "nodes expanded")
    fig.tight_layout()
    files.append(out_dir / "nodes_expanded.png")
    fig.savefig(files[-1], dpi=200)
    plt.close(fig)

    # 2. Weighted A* trade-off: two panels, one axis each
    a_star_models = [m for m in labels if "A*" in m]
    weights = A_STAR_WEIGHTS[: len(a_star_models)]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    expanded = [shortest_summary[m]["nodes_expanded"][0] for m in a_star_models]
    extra = [shortest_summary[m]["extra_pct"][0] for m in a_star_models]
    for ax, values, title, ylabel, value_fmt in (
        (ax1, expanded, "Search effort falls as the weight rises", "mean nodes expanded",
         lambda v: f"{v:,.0f}"),
        (ax2, extra, "...while routes get longer", "mean extra length vs. shortest (%)",
         lambda v: f"{v:.2f}%"),
    ):
        ax.plot(weights, values, color=BLUE, linewidth=2, marker="o", markersize=7)
        ax.yaxis.grid(True, color=GRID, linewidth=1)
        ax.set_xticks(weights)
        ax.set_ylim(0, max(values) * 1.2 if max(values) > 0 else 1)
        for w, v in zip(weights, values):
            ax.annotate(value_fmt(v), (w, v), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=9, color=TEXT)
        _style(ax, title, "heuristic weight w (1.0 = plain A*)", ylabel)
    fig.tight_layout()
    files.append(out_dir / "weight_tradeoff.png")
    fig.savefig(files[-1], dpi=200)
    plt.close(fig)

    # 3. Runtime per shortest-route model
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _hbar(ax, labels, [shortest_summary[m]["runtime_ms"][0] for m in labels],
          lambda v: f"{v:.2f} ms")
    _style(ax, "Mean runtime per route (shortest route)", "milliseconds")
    fig.tight_layout()
    files.append(out_dir / "runtime.png")
    fig.savefig(files[-1], dpi=200)
    plt.close(fig)

    # 4. Step-goal accuracy: distribution of |error| + repeated walking
    step_labels = list(step_summary)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2),
                                   gridspec_kw={"width_ratios": [3, 2]})
    data = [numbers(step_rows, m, "abs_error_pct") for m in step_labels]
    try:  # Matplotlib >= 3.10
        box = ax1.boxplot(data, orientation="horizontal", widths=0.5,
                          patch_artist=True, showfliers=True)
    except TypeError:  # older Matplotlib
        box = ax1.boxplot(data, vert=False, widths=0.5, patch_artist=True, showfliers=True)
    ax1.set_yticks(range(1, len(step_labels) + 1), step_labels)
    for patch in box["boxes"]:
        patch.set_facecolor("#cce3fd")
        patch.set_edgecolor(BLUE)
    for key in ("whiskers", "caps"):
        for line in box[key]:
            line.set_color(BLUE)
    for line in box["medians"]:
        line.set_color(TEXT)
        line.set_linewidth(2)
    for flier in box["fliers"]:
        flier.set(marker="o", markersize=4, markerfacecolor=BLUE,
                  markeredgecolor="white", alpha=0.7)
    ax1.invert_yaxis()
    ax1.xaxis.grid(True, color=GRID, linewidth=1)
    ax1.tick_params(axis="y", colors=TEXT)
    _style(ax1, "How far each route lands from its step goal", "absolute step error (%)")
    _hbar(ax2, step_labels, [step_summary[m]["repeated_m"][0] for m in step_labels],
          lambda v: f"{v:,.0f} m")
    ax2.set_yticklabels([])
    _style(ax2, "Mean repeated walking", "meters walked twice")
    fig.tight_layout()
    files.append(out_dir / "step_goal_accuracy.png")
    fig.savefig(files[-1], dpi=200)
    plt.close(fig)

    return files


# Main

def main():
    parser = argparse.ArgumentParser(description="Compare TrekTech models on seeded campus routes")
    parser.add_argument("--pairs", type=int, default=100, help="number of routes (default 100)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    parser.add_argument("--min-distance", type=float, default=200.0,
                        help="minimum shortest-route length in meters (default 200)")
    parser.add_argument("--stride", type=float, default=DEFAULT_STRIDE_M,
                        help=f"stride length in meters (default {DEFAULT_STRIDE_M})")
    parser.add_argument("--repeats", type=int, default=3,
                        help="timing repeats for shortest-route models (default 3)")
    parser.add_argument("--out", default=str(ROOT / "results"), help="output folder")
    parser.add_argument("--no-charts", action="store_true", help="skip the PNG charts")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    G = load_campus_graph()
    graph_size = (G.number_of_nodes(), G.number_of_edges())

    print(f"\nChoosing {args.pairs} routes (seed {args.seed}) ...")
    routes = choose_routes(G, args.pairs, args.seed, args.min_distance, args.stride)
    print(f"Running {len(SHORTEST_MODELS)} shortest-route models ...")
    shortest_rows = run_shortest(G, routes, args.repeats)
    print(f"Running {len(STEP_MODELS)} step-goal models ...")
    step_rows = run_step_goals(G, routes, args.stride)

    write_csv(out_dir / "shortest_routes.csv", shortest_rows)
    write_csv(out_dir / "step_goals.csv", step_rows)

    shortest_summary = summarize(
        shortest_rows, [m for m, _ in SHORTEST_MODELS],
        ["extra_pct", "runtime_ms", "nodes_expanded", "max_frontier"])
    step_summary = summarize(
        step_rows, [m for m, _ in STEP_MODELS],
        ["abs_error_pct", "repeated_m", "runtime_ms", "nodes_expanded"])

    # Sanity checks: optimal models must match NetworkX on every route
    for model in ("Dijkstra", "Bidirectional Dijkstra", "A* (w=1.0)"):
        s = shortest_summary[model]
        assert s["optimal"] == s["n"], f"{model} was not optimal on every route"
    assert all(r["path_ok"] for r in shortest_rows if r["found"])

    text = write_summary(out_dir / "summary.md", args, routes,
                         shortest_summary, step_summary, graph_size)
    print("\n" + text)

    if not args.no_charts:
        files = make_charts(out_dir, shortest_rows, step_rows, shortest_summary, step_summary)
        print("\nCharts:", ", ".join(f.name for f in files))
    print(f"\nResults written to {out_dir}")


if __name__ == "__main__":
    main()
