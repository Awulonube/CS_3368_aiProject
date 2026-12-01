"""Shared helpers for TrekTech: map loading, edge lengths, the A*
heuristic, step conversion and a common result type for every search."""

import math
from pathlib import Path
from typing import NamedTuple, Optional

import networkx as nx


# Map settings

PLACE_NAME = "Texas Tech University, Lubbock, Texas, USA"

# Smaller area to try if the campus download fails
FALLBACK_POINT = (33.5843, -101.8783)
FALLBACK_DIST_M = 750

REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data"
GRAPH_FILE = DATA_DIR / "texas_tech.graphml"

EARTH_RADIUS_M = 6_371_009


class SearchResult(NamedTuple):
    """What every search returns."""
    path: Optional[list]
    distance_m: Optional[float]
    runtime_s: float
    nodes_expanded: int
    nodes_generated: int
    max_frontier: int


def load_campus_graph(force_download=False, verbose=True):
    """Load the campus walking graph from data/texas_tech.graphml
    (downloading it first if missing) and keep its largest connected part."""
    try:
        import osmnx as ox
    except ImportError:
        if GRAPH_FILE.exists() and not force_download:
            if verbose:
                print(f"OSMnx not installed; reading {GRAPH_FILE} with NetworkX ...")
            G = read_graphml_without_osmnx(GRAPH_FILE)
            return _largest_component(G, verbose)
        raise

    ox.settings.use_cache = True
    ox.settings.log_console = False
    ox.settings.requests_timeout = 120

    if GRAPH_FILE.exists() and not force_download:
        if verbose:
            print(f"Loading saved campus graph from {GRAPH_FILE} ...")
        G = ox.io.load_graphml(GRAPH_FILE)
    else:
        if verbose:
            print("Downloading Texas Tech walking network from OpenStreetMap ...")
        try:
            G = ox.graph_from_place(PLACE_NAME, network_type="walk")
        except Exception as e:
            if verbose:
                print("Campus boundary download failed:", e)
                print("Trying a smaller area around campus ...")
            try:
                G = ox.graph_from_point(
                    FALLBACK_POINT,
                    dist=FALLBACK_DIST_M,
                    network_type="walk",
                )
            except Exception as fallback_error:
                raise RuntimeError(
                    "Could not download the walking network. "
                    "Check the internet connection or place a saved "
                    f"GraphML file at {GRAPH_FILE}."
                ) from fallback_error

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        ox.io.save_graphml(G, GRAPH_FILE)
        if verbose:
            print(f"Campus graph saved to {GRAPH_FILE}")

    return _largest_component(G, verbose)


def _largest_component(G, verbose=True):
    # Keep only nodes that can all reach each other
    largest = max(nx.strongly_connected_components(G), key=len)
    G = G.subgraph(largest).copy()

    if verbose:
        print("Total Nodes:", G.number_of_nodes())
        print("Total Edges:", G.number_of_edges())

    return G


def read_graphml_without_osmnx(path):
    """Read the saved map with NetworkX when OSMnx isn't installed."""
    G = nx.read_graphml(path, force_multigraph=True)
    G = nx.relabel_nodes(G, {n: int(n) for n in G.nodes}, copy=True)
    for _, data in G.nodes(data=True):
        data["x"] = float(data["x"])
        data["y"] = float(data["y"])
    for *_, data in G.edges(keys=True, data=True):
        data["length"] = float(data["length"])
    return G


def default_test_pair(G):
    """Start and end nodes used for the demo route."""
    nodes = list(G.nodes)
    return nodes[0], nodes[-1]


def edge_length(G, u, v):
    """Meters from u to v, using the shortest edge if there are several."""
    if G.is_multigraph():
        return min(data["length"] for data in G[u][v].values())
    return G[u][v]["length"]


def great_circle_m(lat1, lon1, lat2, lon2):
    """Straight-line distance in meters between two lat/lon points."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = phi2 - phi1
    d_lambda = math.radians(lon2 - lon1)
    a = (math.sin(d_phi / 2) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2)
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def straight_line_heuristic(G, goal):
    """A* heuristic: straight-line meters from a node to the goal.
    Never overestimates, since no path is shorter than a straight line."""
    goal_y = G.nodes[goal]["y"]
    goal_x = G.nodes[goal]["x"]
    cache = {}

    def h(node):
        if node not in cache:
            data = G.nodes[node]
            cache[node] = great_circle_m(data["y"], data["x"], goal_y, goal_x)
        return cache[node]

    return h


def reconstruct_path(came_from, current):
    """Walk the came_from links back to the start."""
    path = [current]
    while came_from[current] is not None:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def path_length_m(G, path):
    """Total length of a path in meters."""
    return sum(edge_length(G, u, v) for u, v in zip(path, path[1:]))


def verify_against_networkx(G, start, goal):
    """Shortest distance from NetworkX, used to check our results."""
    return nx.shortest_path_length(G, source=start, target=goal, weight="length")


# Steps

DEFAULT_STRIDE_M = 0.76


def stride_from_height(height_cm):
    """Rough stride length: about 41% of height."""
    return 0.414 * height_cm / 100


def distance_to_steps(distance_m, stride_m=DEFAULT_STRIDE_M):
    return distance_m / stride_m


def steps_to_distance(steps, stride_m=DEFAULT_STRIDE_M):
    return steps * stride_m


def repeated_length_m(G, path):
    """Meters of the route that repeat a street already walked."""
    seen = set()
    repeated = 0.0
    for u, v in zip(path, path[1:]):
        segment = frozenset((u, v))
        if segment in seen:
            repeated += edge_length(G, u, v)
        seen.add(segment)
    return repeated


class StepReport(NamedTuple):
    distance_m: float
    steps: float
    target_steps: Optional[float]
    step_error: Optional[float]
    step_error_pct: Optional[float]
    repeated_m: float


def step_report(G, path, stride_m=DEFAULT_STRIDE_M, target_steps=None):
    """Steps for a route, and how far it is from the step goal."""
    distance = path_length_m(G, path)
    steps = distance_to_steps(distance, stride_m)
    error = error_pct = None
    if target_steps:
        error = steps - target_steps
        error_pct = 100 * error / target_steps
    return StepReport(distance, steps, target_steps, error, error_pct,
                      repeated_length_m(G, path))


def print_step_report(report, stride_m=DEFAULT_STRIDE_M):
    print(f"Stride Length:     {stride_m:.2f} meters")
    print(f"Estimated Steps:   {report.steps:,.0f}")
    if report.target_steps:
        print(f"Step Goal:         {report.target_steps:,.0f}")
        print(f"Step Goal Error:   {report.step_error:+,.0f} steps "
              f"({report.step_error_pct:+.2f}%)")
    print(f"Repeated Walking:  {report.repeated_m:.2f} meters")


def print_metrics(title, result):
    """Print search metrics in a consistent format."""
    print(f"\n--- {title} ---")
    print(f"Run Time:          {result.runtime_s:.6f} seconds")
    print(f"Nodes Expanded:    {result.nodes_expanded}")
    print(f"Nodes Generated:   {result.nodes_generated}")
    print(f"Max Frontier Size: {result.max_frontier}")
    if result.path is not None:
        print(f"Path Length:       {len(result.path)} nodes")
        print(f"Walking Distance:  {result.distance_m:.2f} meters")
    else:
        print("No route found.")
