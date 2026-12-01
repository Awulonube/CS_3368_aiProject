"""Weighted A* and the step-goal Weighted A* search."""

import argparse
import heapq
import itertools
import sys
import time
from pathlib import Path

# Lets this file import common.py from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (  # noqa: E402
    DEFAULT_STRIDE_M,
    SearchResult,
    default_test_pair,
    edge_length,
    load_campus_graph,
    print_metrics,
    print_step_report,
    reconstruct_path,
    step_report,
    steps_to_distance,
    straight_line_heuristic,
    stride_from_height,
    verify_against_networkx,
)


def weighted_a_star(graph, start, goal, weight=1.5, heuristic=None):
    """Weighted A*: f = g + weight * h. weight = 1.0 is plain A*;
    higher weights search fewer nodes but may return longer routes."""
    if heuristic is None:
        heuristic = straight_line_heuristic(graph, goal)

    start_time = time.perf_counter()

    # Frontier entries: (f, tie breaker, g, node)
    tie = itertools.count()
    frontier = []
    heapq.heappush(frontier, (weight * heuristic(start), next(tie), 0.0, start))

    came_from = {start: None}
    g_score = {start: 0.0}

    nodes_expanded = 0
    nodes_generated = 1
    max_frontier_size = 1

    while frontier:
        _, _, current_g, current_node = heapq.heappop(frontier)

        # Skip old entries for nodes we already reached more cheaply
        if current_g > g_score[current_node]:
            continue
        nodes_expanded += 1

        if current_node == goal:
            return SearchResult(
                path=reconstruct_path(came_from, current_node),
                distance_m=current_g,
                runtime_s=time.perf_counter() - start_time,
                nodes_expanded=nodes_expanded,
                nodes_generated=nodes_generated,
                max_frontier=max_frontier_size,
            )

        for neighbor in graph.neighbors(current_node):
            tentative_g = current_g + edge_length(graph, current_node, neighbor)

            if tentative_g < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current_node
                g_score[neighbor] = tentative_g
                f_score = tentative_g + weight * heuristic(neighbor)
                heapq.heappush(frontier, (f_score, next(tie), tentative_g, neighbor))
                nodes_generated += 1
                max_frontier_size = max(max_frontier_size, len(frontier))

    # No route found
    return SearchResult(
        path=None,
        distance_m=None,
        runtime_s=time.perf_counter() - start_time,
        nodes_expanded=nodes_expanded,
        nodes_generated=nodes_generated,
        max_frontier=max_frontier_size,
    )


def step_goal_a_star(graph, start, goal, target_m, weight=1.5,
                     heuristic="exact", bucket_m=10.0, max_expansions=200_000,
                     allow_revisits=None):
    """Shortest walk from start to goal that is at least target_m long.

    State: (node, previous node, distance walked in bucket_m steps).
    Heuristic: the larger of the distance left to the goal and the meters
    still needed for the step goal, so it never overestimates.
    "exact" gets the distance left from one backward Dijkstra; "straight"
    uses straight-line distance.
    """
    # First try without revisiting any node; if that fails (for example a
    # loop from a dead end), retry allowing revisits but no U-turns.
    if allow_revisits is None:
        result = step_goal_a_star(graph, start, goal, target_m, weight, heuristic,
                                  bucket_m, min(max_expansions, 50_000),
                                  allow_revisits=False)
        if result.path is not None:
            return result
        retry = step_goal_a_star(graph, start, goal, target_m, weight, heuristic,
                                 bucket_m, max_expansions, allow_revisits=True)
        return retry._replace(
            runtime_s=result.runtime_s + retry.runtime_s,
            nodes_expanded=result.nodes_expanded + retry.nodes_expanded,
            nodes_generated=result.nodes_generated + retry.nodes_generated,
            max_frontier=max(result.max_frontier, retry.max_frontier),
        )

    start_time = time.perf_counter()
    nodes_expanded = 0
    nodes_generated = 1
    max_frontier_size = 1

    if heuristic == "exact":
        to_goal, pre_expanded, pre_generated = _distances_to(graph, goal)
        nodes_expanded += pre_expanded
        nodes_generated += pre_generated
        if start not in to_goal:
            return SearchResult(None, None, time.perf_counter() - start_time,
                                nodes_expanded, nodes_generated, max_frontier_size)
        goal_distance = to_goal.get
    else:
        goal_distance = straight_line_heuristic(graph, goal)

    def h(node, walked):
        return max(goal_distance(node), target_m - walked)

    # Each search node: (graph node, parent record, meters walked)
    records = [(start, None, 0.0)]
    best_walked = {(start, None, 0): 0.0}

    def on_route(record_id, node):
        while record_id is not None:
            if records[record_id][0] == node:
                return True
            record_id = records[record_id][1]
        return False

    # Frontier entries: (f, -walked, record id); ties favor longer walks
    frontier = [(weight * h(start, 0.0), 0.0, 0)]

    while frontier and nodes_expanded < max_expansions:
        _, _, record_id = heapq.heappop(frontier)
        node, parent_id, walked = records[record_id]
        prev = records[parent_id][0] if parent_id is not None else None
        if walked > best_walked[(node, prev, int(walked // bucket_m))]:
            continue  # old entry
        nodes_expanded += 1

        if node == goal and walked >= target_m:
            path = []
            while record_id is not None:
                path.append(records[record_id][0])
                record_id = records[record_id][1]
            path.reverse()
            return SearchResult(path, walked, time.perf_counter() - start_time,
                                nodes_expanded, nodes_generated, max_frontier_size)

        neighbors = list(graph.successors(node))
        dead_end = len(set(neighbors)) <= 1
        for neighbor in neighbors:
            if allow_revisits:
                if neighbor == prev and not dead_end:
                    continue  # no immediate U-turns
            elif not (neighbor == goal == start) and on_route(record_id, neighbor):
                continue  # already on this route
            if goal_distance(neighbor) is None:
                continue  # goal unreachable from there
            new_walked = walked + edge_length(graph, node, neighbor)
            key = (neighbor, node, int(new_walked // bucket_m))
            if new_walked < best_walked.get(key, float("inf")):
                best_walked[key] = new_walked
                records.append((neighbor, record_id, new_walked))
                f = new_walked + weight * h(neighbor, new_walked)
                heapq.heappush(frontier, (f, -new_walked, len(records) - 1))
                nodes_generated += 1
                max_frontier_size = max(max_frontier_size, len(frontier))

    # No route found, or the search limit was reached
    return SearchResult(None, None, time.perf_counter() - start_time,
                        nodes_expanded, nodes_generated, max_frontier_size)


def _distances_to(graph, goal):
    """Walking distance from every node to the goal (backward Dijkstra)."""
    distances = {goal: 0.0}
    frontier = [(0.0, goal)]
    expanded = generated = 0
    while frontier:
        d, node = heapq.heappop(frontier)
        if d > distances[node]:
            continue
        expanded += 1
        for prev in graph.predecessors(node):
            nd = d + edge_length(graph, prev, node)
            if nd < distances.get(prev, float("inf")):
                distances[prev] = nd
                heapq.heappush(frontier, (nd, prev))
                generated += 1
    return distances, expanded, generated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Weighted A* on the Texas Tech campus graph")
    parser.add_argument("--weight", type=float, default=1.5,
                        help="heuristic weight (1.0 = plain A*, default 1.5)")
    parser.add_argument("--no-plot", action="store_true", help="skip the route plot")
    parser.add_argument("--steps", type=float,
                        help="step goal: find a walk of at least this many steps")
    parser.add_argument("--stride", type=float,
                        help=f"stride length in meters (default {DEFAULT_STRIDE_M})")
    parser.add_argument("--height-cm", type=float,
                        help="estimate stride from height instead of --stride")
    parser.add_argument("--heuristic", choices=["exact", "straight"], default="exact",
                        help="step-goal heuristic (default exact)")
    args = parser.parse_args()

    if args.stride:
        stride_m = args.stride
    elif args.height_cm:
        stride_m = stride_from_height(args.height_cm)
    else:
        stride_m = DEFAULT_STRIDE_M

    G = load_campus_graph()

    start_node, goal_node = default_test_pair(G)
    print("\nStart Node:", start_node)
    print("Goal Node:", goal_node)

    print(f"\nRunning Weighted A* Search (weight = {args.weight})...")
    result = weighted_a_star(G, start_node, goal_node, weight=args.weight)
    print_metrics("WEIGHTED A* METRICS", result)

    if result.path is None:
        print("No valid path found between the start and goal nodes.")
        sys.exit(1)

    # Compare with the true shortest distance from NetworkX
    optimal = verify_against_networkx(G, start_node, goal_node)
    extra_pct = 100 * (result.distance_m - optimal) / optimal if optimal else 0.0
    print("\n--- COMPARISON WITH SHORTEST ROUTE ---")
    print(f"Weighted A* Distance: {result.distance_m:.2f} meters")
    print(f"NetworkX Distance:    {optimal:.2f} meters")
    print(f"Extra Length:         {extra_pct:.2f}%")
    if args.weight <= 1.0:
        # Plain A* should always find the shortest route
        assert abs(result.distance_m - optimal) < 1e-6
        print("A* verification passed!")

    print("\n--- STEPS ---")
    print_step_report(step_report(G, result.path, stride_m), stride_m)

    routes = [(result.path, "blue")]
    title = f"Weighted A* Route (Weight = {args.weight})"

    if args.steps:
        target_m = steps_to_distance(args.steps, stride_m)
        print(f"\nRunning Step-Goal Weighted A* ({args.steps:,.0f} steps "
              f"= {target_m:.0f} meters, weight = {args.weight}, "
              f"heuristic = {args.heuristic})...")
        step_result = step_goal_a_star(G, start_node, goal_node, target_m,
                                       weight=args.weight, heuristic=args.heuristic)
        print_metrics("STEP-GOAL WEIGHTED A* METRICS", step_result)
        if step_result.path is not None:
            print_step_report(
                step_report(G, step_result.path, stride_m, args.steps), stride_m)
            routes.append((step_result.path, "orange"))
            title = (f"Weighted A* (blue) vs {args.steps:,.0f}-Step Route "
                     f"(orange), Weight = {args.weight}")
        else:
            print("Search limit reached; try a higher --weight (e.g. 1.5).")

    if not args.no_plot:
        import matplotlib.pyplot as plt
        import osmnx as ox

        if len(routes) == 1:
            fig, ax = ox.plot_graph_route(
                G, result.path, route_color="blue", route_linewidth=3,
                node_size=0, show=False, close=False,
            )
        else:
            fig, ax = ox.plot_graph_routes(
                G, [r[0] for r in routes], route_colors=[r[1] for r in routes],
                route_linewidths=3, node_size=0, show=False, close=False,
            )
        ax.set_title(title, fontsize=14)
        plt.show()
