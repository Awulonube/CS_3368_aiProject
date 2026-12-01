"""Shared code for the TrekTech project.

Everything both algorithms need lives here, so they always run on the
same map, measure edges the same way, and return results in the same
shape:

- load_campus_graph()   one cached Texas Tech walking graph for everyone
- edge_length()         shortest of any parallel edges between two nodes
- straight_line_heuristic() / great_circle_m()   A* heuristic in meters
- SearchResult          common return type for every search algorithm
- default_test_pair()   the start/goal pair used in the slides
- verify_against_networkx()  library baseline for checking distances
- steps_to_distance() / step_report()   stride-based step counts and
                        step-goal error for any route

OSMnx is imported only inside load_campus_graph(), so the algorithms
and tests can run on small hand-built graphs without it.
"""

import math
from pathlib import Path
from typing import NamedTuple, Optional

import networkx as nx


# Map settings

PLACE_NAME = "Texas Tech University, Lubbock, Texas, USA"

# Used if the campus boundary download fails
FALLBACK_POINT = (33.5843, -101.8783)
FALLBACK_DIST_M = 750

REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data"
GRAPH_FILE = DATA_DIR / "texas_tech.graphml"

# Mean Earth radius used by OSMnx, so our straight-line distances match
EARTH_RADIUS_M = 6_371_009


# Result type shared by every algorithm

class SearchResult(NamedTuple):
    """What every search returns.

    It is a NamedTuple, so it can be used by name (result.distance_m)
    or unpacked like a tuple.
    """
    path: Optional[list]
    distance_m: Optional[float]
    runtime_s: float
    nodes_expanded: int
    nodes_generated: int
    max_frontier: int


# Loading the campus graph

def load_campus_graph(force_download=False, verbose=True):
    """Return the Texas Tech walking graph, restricted to its largest
    strongly connected component so every node can reach every other.

    The first run downloads from OpenStreetMap and saves
    data/texas_tech.graphml; later runs load that file.

    If OSMnx is not installed but the saved file exists, the file is
    read with NetworkX alone, so the algorithms can still run.
    """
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
    largest = max(nx.strongly_connected_components(G), key=len)
    G = G.subgraph(largest).copy()

    if verbose:
        print("Total Nodes:", G.number_of_nodes())
        print("Total Edges:", G.number_of_edges())

    return G


def read_graphml_without_osmnx(path):
    """Read an OSMnx GraphML file with NetworkX only, converting the
    fields the algorithms use (node IDs, x, y, length) like OSMnx does."""
    G = nx.read_graphml(path, force_multigraph=True)
    G = nx.relabel_nodes(G, {n: int(n) for n in G.nodes}, copy=True)
    for _, data in G.nodes(data=True):
        data["x"] = float(data["x"])
        data["y"] = float(data["y"])
    for *_, data in G.edges(keys=True, data=True):
        data["length"] = float(data["length"])
    return G


def default_test_pair(G):
    """The start/goal pair used in the slides: first and last node
    of the connected campus graph."""
    nodes = list(G.nodes)
    return nodes[0], nodes[-1]


# Edge costs and heuristic

def edge_length(G, u, v):
    """Walking length in meters from u to v.

    OSM graphs can have several parallel edges between the same two
    nodes, so always take the shortest one.
    """
    if G.is_multigraph():
        return min(data["length"] for data in G[u][v].values())
    return G[u][v]["length"]


def great_circle_m(lat1, lon1, lat2, lon2):
    """Straight-line (great-circle) distance in meters (haversine)."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = phi2 - phi1
    d_lambda = math.radians(lon2 - lon1)
    a = (math.sin(d_phi / 2) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2)
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def straight_line_heuristic(G, goal):
    """Return h(node): straight-line meters from node to goal.

    Admissible, since no walking path is shorter than a straight line.
    Values are cached so each node is only computed once per search.
    """
    goal_y = G.nodes[goal]["y"]
    goal_x = G.nodes[goal]["x"]
    cache = {}

    def h(node):
        if node not in cache:
            data = G.nodes[node]
            cache[node] = great_circle_m(data["y"], data["x"], goal_y, goal_x)
        return cache[node]

    return h


# Helpers shared by the algorithms

def reconstruct_path(came_from, current):
    """Follow came_from links back to the start and return the path
    from start to current."""
    path = [current]
    while came_from[current] is not None:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def path_length_m(G, path):
    """Total walking length of a path, re-measured edge by edge."""
    return sum(edge_length(G, u, v) for u, v in zip(path, path[1:]))


def verify_against_networkx(G, start, goal):
    """Shortest distance from NetworkX: the library baseline."""
    return nx.shortest_path_length(G, source=start, target=goal, weight="length")


# Steps and step goals

# Average walking stride (about 2.5 ft). Users can override it.
DEFAULT_STRIDE_M = 0.76


def stride_from_height(height_cm):
    """Rule-of-thumb stride length: about 41.4% of height."""
    return 0.414 * height_cm / 100


def distance_to_steps(distance_m, stride_m=DEFAULT_STRIDE_M):
    return distance_m / stride_m


def steps_to_distance(steps, stride_m=DEFAULT_STRIDE_M):
    return steps * stride_m


def repeated_length_m(G, path):
    """Meters of the route that walk a street segment already walked
    (in either direction). 0 means the route never doubles back."""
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
    step_error: Optional[float]        # steps walked minus the goal
    step_error_pct: Optional[float]    # step_error as % of the goal
    repeated_m: float


def step_report(G, path, stride_m=DEFAULT_STRIDE_M, target_steps=None):
    """Turn a route into steps, and compare it with a step goal."""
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
    """Print the metrics in the same format for every algorithm."""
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
