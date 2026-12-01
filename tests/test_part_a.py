"""Part A checks on small hand-built graphs (no map download needed).

Run from the repository root:  python3 -m pytest -q
"""

import random
import sys
from pathlib import Path

import networkx as nx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "emmanuel"))
sys.path.insert(0, str(ROOT / "ebun"))

from common import edge_length, great_circle_m, path_length_m  # noqa: E402
from emmanuel import dijkstra  # noqa: E402
from ebun import weighted_a_star  # noqa: E402


def make_campus_like_graph(seed, rows=12, cols=12):
    """A grid of walkways around Lubbock with lat/lon on each node,
    two-way edges, some parallel edges, and every edge at least as
    long as the straight line (as in real OSM data)."""
    rng = random.Random(seed)
    G = nx.MultiDiGraph()
    for r in range(rows):
        for c in range(cols):
            G.add_node((r, c),
                       y=33.58 + r * 0.0005 + rng.uniform(-1e-4, 1e-4),
                       x=-101.88 + c * 0.0005 + rng.uniform(-1e-4, 1e-4))

    def connect(u, v):
        straight = great_circle_m(G.nodes[u]["y"], G.nodes[u]["x"],
                                  G.nodes[v]["y"], G.nodes[v]["x"])
        length = straight * rng.uniform(1.0, 1.6)
        G.add_edge(u, v, length=length)
        G.add_edge(v, u, length=length)
        if rng.random() < 0.2:  # a longer parallel path
            G.add_edge(u, v, length=length * rng.uniform(1.1, 2.0))

    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols and rng.random() < 0.85:
                connect((r, c), (r, c + 1))
            if r + 1 < rows and rng.random() < 0.85:
                connect((r, c), (r + 1, c))
    largest = max(nx.strongly_connected_components(G), key=len)
    return G.subgraph(largest).copy()


def parallel_edge_graph():
    """a -> b has two edges; the FIRST one is the long one.
    The old ebun.py used [0] and would report 100 m instead of 10 m."""
    G = nx.MultiDiGraph()
    G.add_node("a", y=33.5800, x=-101.8800)
    G.add_node("b", y=33.58001, x=-101.88001)
    G.add_edge("a", "b", length=100.0)
    G.add_edge("a", "b", length=10.0)
    return G


ALGORITHMS = {
    "dijkstra": lambda G, s, t: dijkstra(G, s, t),
    "a_star_w1": lambda G, s, t: weighted_a_star(G, s, t, weight=1.0),
}


@pytest.mark.parametrize("name", ALGORITHMS)
def test_uses_shortest_parallel_edge(name):
    G = parallel_edge_graph()
    result = ALGORITHMS[name](G, "a", "b")
    assert result.path == ["a", "b"]
    assert result.distance_m == pytest.approx(10.0)
    assert edge_length(G, "a", "b") == 10.0


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("name", ALGORITHMS)
def test_optimal_algorithms_match_networkx(name, seed):
    G = make_campus_like_graph(seed)
    nodes = list(G.nodes)
    rng = random.Random(100 + seed)
    for _ in range(20):
        s, t = rng.sample(nodes, 2)
        result = ALGORITHMS[name](G, s, t)
        expected = nx.shortest_path_length(G, s, t, weight="length")
        assert result.distance_m == pytest.approx(expected)
        assert result.path[0] == s and result.path[-1] == t
        assert path_length_m(G, result.path) == pytest.approx(result.distance_m)


@pytest.mark.parametrize("weight", [1.2, 1.5, 2.0, 3.0])
def test_weighted_a_star_is_valid_and_not_shorter_than_optimal(weight):
    G = make_campus_like_graph(7)
    nodes = list(G.nodes)
    rng = random.Random(7)
    for _ in range(20):
        s, t = rng.sample(nodes, 2)
        result = weighted_a_star(G, s, t, weight=weight)
        optimal = nx.shortest_path_length(G, s, t, weight="length")
        assert result.path[0] == s and result.path[-1] == t
        assert path_length_m(G, result.path) == pytest.approx(result.distance_m)
        assert result.distance_m >= optimal - 1e-9
        # Weighted A* guarantee: at most weight x optimal
        assert result.distance_m <= weight * optimal + 1e-6


def test_no_stale_entries_counted():
    # With a consistent heuristic (w = 1) and stale entries skipped,
    # every node is expanded at most once.
    G = make_campus_like_graph(3)
    nodes = list(G.nodes)
    s, t = nodes[0], nodes[-1]
    for result in (dijkstra(G, s, t), weighted_a_star(G, s, t, weight=1.0)):
        assert result.nodes_expanded <= G.number_of_nodes()
        assert result.nodes_generated >= result.nodes_expanded


@pytest.mark.parametrize("name", ALGORITHMS)
def test_no_route_returns_none(name):
    G = nx.MultiDiGraph()
    G.add_node("a", y=33.58, x=-101.88)
    G.add_node("b", y=33.59, x=-101.87)  # no edges: unreachable
    result = ALGORITHMS[name](G, "a", "b")
    assert result.path is None
    assert result.distance_m is None


def test_weighted_a_star_expands_fewer_nodes_on_average():
    G = make_campus_like_graph(11, rows=20, cols=20)
    nodes = list(G.nodes)
    rng = random.Random(11)
    d_total = a_total = 0
    for _ in range(30):
        s, t = rng.sample(nodes, 2)
        d_total += dijkstra(G, s, t).nodes_expanded
        a_total += weighted_a_star(G, s, t, weight=1.5).nodes_expanded
    assert a_total < d_total
