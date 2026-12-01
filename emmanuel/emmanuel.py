import argparse
import heapq
import sys
import time
from pathlib import Path

# Make common.py (in the repository root) importable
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
    repeated_length_m,
    step_report,
    steps_to_distance,
    stride_from_height,
    verify_against_networkx,
)


# Implementing Dijkstra's Algorithm

def dijkstra(graph, start, goal):

    start_time = time.perf_counter()

    # Priority queue: (distance, node)
    frontier = []
    heapq.heappush(frontier, (0.0, start))

    # Track shortest known distances
    distances = {start: 0.0}

    # Track previous nodes
    came_from = {start: None}

    # Performance metrics
    nodes_expanded = 0
    nodes_generated = 1
    max_frontier_size = 1

    while frontier:

        current_distance, current_node = heapq.heappop(frontier)

        # Skip outdated queue entries
        if current_distance > distances[current_node]:
            continue

        nodes_expanded += 1

        # Check if destination is reached
        if current_node == goal:
            return SearchResult(
                path=reconstruct_path(came_from, current_node),
                distance_m=distances[goal],
                runtime_s=time.perf_counter() - start_time,
                nodes_expanded=nodes_expanded,
                nodes_generated=nodes_generated,
                max_frontier=max_frontier_size,
            )

        # Expand neighboring nodes
        for neighbor in graph.neighbors(current_node):

            # Shortest of any parallel edges
            tentative_distance = current_distance + edge_length(
                graph, current_node, neighbor
            )

            # Check whether the new path is better
            if tentative_distance < distances.get(neighbor, float("inf")):
                distances[neighbor] = tentative_distance
                came_from[neighbor] = current_node
                heapq.heappush(frontier, (tentative_distance, neighbor))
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


# Dijkstra to every node (used by the step-goal search)

def dijkstra_all(graph, source, reverse=False):
    """Run Dijkstra until every reachable node is settled.

    reverse=False: distances FROM source; parent[n] is the node before n.
    reverse=True:  distances TO source (edges followed backwards);
                   parent[n] is the next node on the way to source.

    Returns (distances, parent, nodes_expanded, nodes_generated, max_frontier).
    """
    frontier = [(0.0, source)]
    distances = {source: 0.0}
    parent = {source: None}
    nodes_expanded = 0
    nodes_generated = 1
    max_frontier_size = 1

    while frontier:
        current_distance, current_node = heapq.heappop(frontier)
        if current_distance > distances[current_node]:
            continue
        nodes_expanded += 1

        if reverse:
            edges = ((n, edge_length(graph, n, current_node))
                     for n in graph.predecessors(current_node))
        else:
            edges = ((n, edge_length(graph, current_node, n))
                     for n in graph.successors(current_node))

        for neighbor, length in edges:
            tentative_distance = current_distance + length
            if tentative_distance < distances.get(neighbor, float("inf")):
                distances[neighbor] = tentative_distance
                parent[neighbor] = current_node
                heapq.heappush(frontier, (tentative_distance, neighbor))
                nodes_generated += 1
                max_frontier_size = max(max_frontier_size, len(frontier))

    return distances, parent, nodes_expanded, nodes_generated, max_frontier_size


# Bidirectional Dijkstra

def bidirectional_dijkstra(graph, start, goal):
    """Search forward from start and backward from goal at the same time,
    always growing the smaller frontier, and stop once no better meeting
    point can exist (top of forward queue + top of backward queue >= best)."""
    start_time = time.perf_counter()

    if start == goal:
        return SearchResult([start], 0.0, time.perf_counter() - start_time, 1, 1, 1)

    inf = float("inf")
    distances = ({start: 0.0}, {goal: 0.0})      # 0 = forward, 1 = backward
    parent = ({start: None}, {goal: None})
    frontiers = ([(0.0, start)], [(0.0, goal)])

    best = inf
    meeting_node = None
    nodes_expanded = 0
    nodes_generated = 2
    max_frontier_size = 2

    while frontiers[0] and frontiers[1]:
        if frontiers[0][0][0] + frontiers[1][0][0] >= best:
            break

        side = 0 if len(frontiers[0]) <= len(frontiers[1]) else 1
        current_distance, current_node = heapq.heappop(frontiers[side])
        if current_distance > distances[side][current_node]:
            continue
        nodes_expanded += 1

        if side == 0:
            edges = ((n, edge_length(graph, current_node, n))
                     for n in graph.successors(current_node))
        else:
            edges = ((n, edge_length(graph, n, current_node))
                     for n in graph.predecessors(current_node))

        for neighbor, length in edges:
            tentative_distance = current_distance + length
            if tentative_distance < distances[side].get(neighbor, inf):
                distances[side][neighbor] = tentative_distance
                parent[side][neighbor] = current_node
                heapq.heappush(frontiers[side], (tentative_distance, neighbor))
                nodes_generated += 1
                max_frontier_size = max(max_frontier_size,
                                        len(frontiers[0]) + len(frontiers[1]))

            # Did the two searches meet at this neighbor?
            if neighbor in distances[1 - side]:
                total = distances[0][neighbor] + distances[1][neighbor]
                if total < best:
                    best = total
                    meeting_node = neighbor

    runtime = time.perf_counter() - start_time
    if meeting_node is None:
        return SearchResult(None, None, runtime, nodes_expanded,
                            nodes_generated, max_frontier_size)

    # start -> meeting node, then meeting node -> goal
    path = reconstruct_path(parent[0], meeting_node)
    node = parent[1][meeting_node]
    while node is not None:
        path.append(node)
        node = parent[1][node]

    return SearchResult(path, best, runtime, nodes_expanded,
                        nodes_generated, max_frontier_size)


# Step goal: via-point method

def step_goal_via_point(graph, start, goal, target_m,
                        candidates=25, overlap_penalty=0.5):
    """Find a walk start -> w -> goal whose length is close to target_m.

    1. Dijkstra from start gives d(start, w) for every node w.
    2. Dijkstra backwards from goal gives d(w, goal) for every node w.
    3. Rank every w by |d(start, w) + d(w, goal) - target_m|.
    4. Of the best `candidates`, pick the route with the smallest
       error + overlap_penalty * (meters walked twice), so the walk
       does not just go out and back on the same street.

    If target_m is shorter than the shortest route, the shortest route
    is returned (a walk can't be shorter than that).
    """
    start_time = time.perf_counter()

    from_start, parent_f, exp_f, gen_f, front_f = dijkstra_all(graph, start)
    to_goal, parent_b, exp_b, gen_b, front_b = dijkstra_all(graph, goal, reverse=True)

    def metrics(path, distance):
        return SearchResult(path, distance, time.perf_counter() - start_time,
                            exp_f + exp_b, gen_f + gen_b, max(front_f, front_b))

    if goal not in from_start:
        return metrics(None, None)

    def route_through(w):
        path = reconstruct_path(parent_f, w)
        node = parent_b[w]
        while node is not None:
            path.append(node)
            node = parent_b[node]
        return path

    shortest = from_start[goal]
    if target_m <= shortest:
        return metrics(route_through(goal), shortest)

    ranked = sorted(
        (w for w in from_start if w in to_goal),
        key=lambda w: abs(from_start[w] + to_goal[w] - target_m),
    )[:candidates]

    best_path, best_distance, best_score = None, None, float("inf")
    for w in ranked:
        path = route_through(w)
        distance = from_start[w] + to_goal[w]
        score = (abs(distance - target_m)
                 + overlap_penalty * repeated_length_m(graph, path))
        if score < best_score:
            best_path, best_distance, best_score = path, distance, score

    return metrics(best_path, best_distance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dijkstra on the Texas Tech campus graph")
    parser.add_argument("--no-plot", action="store_true", help="skip the route plot")
    parser.add_argument("--steps", type=float,
                        help="step goal: find a walk close to this many steps")
    parser.add_argument("--stride", type=float,
                        help=f"stride length in meters (default {DEFAULT_STRIDE_M})")
    parser.add_argument("--height-cm", type=float,
                        help="estimate stride from height instead of --stride")
    args = parser.parse_args()

    if args.stride:
        stride_m = args.stride
    elif args.height_cm:
        stride_m = stride_from_height(args.height_cm)
    else:
        stride_m = DEFAULT_STRIDE_M

    print("Loading Texas Tech campus map...")
    G = load_campus_graph()

    start_node, goal_node = default_test_pair(G)
    print("\nStart Node:", start_node)
    print("Goal Node:", goal_node)

    print("\nRunning Dijkstra's Algorithm...")
    result = dijkstra(G, start_node, goal_node)
    print_metrics("DIJKSTRA METRICS", result)

    if result.path is None:
        print("No valid path found between the selected nodes.")
        sys.exit(1)

    print("\nRunning Bidirectional Dijkstra...")
    bi_result = bidirectional_dijkstra(G, start_node, goal_node)
    print_metrics("BIDIRECTIONAL DIJKSTRA METRICS", bi_result)

    # Verify against NetworkX
    expected_distance = verify_against_networkx(G, start_node, goal_node)
    print("\n--- VERIFICATION ---")
    print(f"Dijkstra Distance:       {result.distance_m:.2f} meters")
    print(f"Bidirectional Distance:  {bi_result.distance_m:.2f} meters")
    print(f"NetworkX Distance:       {expected_distance:.2f} meters")
    assert abs(result.distance_m - expected_distance) < 1e-6
    assert abs(bi_result.distance_m - expected_distance) < 1e-6
    print("Dijkstra verification passed!")

    print("\n--- STEPS (SHORTEST ROUTE) ---")
    print_step_report(step_report(G, result.path, stride_m), stride_m)

    routes = [(result.path, "red", "Shortest")]
    title = "Dijkstra's Shortest Path - Texas Tech University"

    if args.steps:
        target_m = steps_to_distance(args.steps, stride_m)
        print(f"\nRunning Via-Point Step-Goal Search ({args.steps:,.0f} steps "
              f"= {target_m:.0f} meters)...")
        step_result = step_goal_via_point(G, start_node, goal_node, target_m)
        print_metrics("VIA-POINT STEP-GOAL METRICS", step_result)
        if step_result.path is not None:
            print_step_report(
                step_report(G, step_result.path, stride_m, args.steps), stride_m)
            routes.append((step_result.path, "orange", "Step goal"))
            title = f"Shortest (red) vs {args.steps:,.0f}-Step Route (orange)"

    if not args.no_plot:
        import matplotlib.pyplot as plt
        import osmnx as ox

        if len(routes) == 1:
            fig, ax = ox.plot_graph_route(
                G, result.path, route_color="red", route_linewidth=4,
                node_size=0, show=False, close=False,
            )
        else:
            fig, ax = ox.plot_graph_routes(
                G, [r[0] for r in routes], route_colors=[r[1] for r in routes],
                route_linewidths=4, node_size=0, show=False, close=False,
            )
        ax.set_title(title, fontsize=14)
        plt.show()
