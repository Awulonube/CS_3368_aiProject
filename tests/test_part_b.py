"""Part B checks: steps, bidirectional Dijkstra, and both step-goal searches.
Runs on small hand-built graphs (no map download needed).

Run from the repository root:  python3 -m pytest -q
"""

import random
import sys
from pathlib import Path

import networkx as nx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "emmanuel"))
sys.path.insert(0, str(ROOT / "ebun"))

from common import (  # noqa: E402
    DEFAULT_STRIDE_M,
    distance_to_steps,
    path_length_m,
    repeated_length_m,
    step_report,
    steps_to_distance,
    stride_from_height,
)
from emmanuel import bidirectional_dijkstra, dijkstra_all, step_goal_via_point  # noqa: E402
from ebun import step_goal_a_star  # noqa: E402
from test_part_a import make_campus_like_graph  # noqa: E402


def is_valid_route(G, path, start, goal):
    return (path[0] == start and path[-1] == goal
            and all(G.has_edge(u, v) for u, v in zip(path, path[1:])))


# Steps

def test_steps_round_trip():
    assert distance_to_steps(steps_to_distance(3000)) == pytest.approx(3000)
    assert steps_to_distance(1000) == pytest.approx(1000 * DEFAULT_STRIDE_M)


def test_stride_from_height():
    assert stride_from_height(180) == pytest.approx(0.7452)


def test_repeated_length_counts_doubling_back():
    G = nx.MultiDiGraph()
    G.add_edge("a", "b", length=10.0)
    G.add_edge("b", "a", length=10.0)
    G.add_edge("b", "c", length=5.0)
    assert repeated_length_m(G, ["a", "b", "c"]) == 0
    assert repeated_length_m(G, ["a", "b", "a"]) == pytest.approx(10.0)


def test_step_report_error():
    G = nx.MultiDiGraph()
    G.add_edge("a", "b", length=760.0)
    report = step_report(G, ["a", "b"], stride_m=0.76, target_steps=800)
    assert report.steps == pytest.approx(1000)
    assert report.step_error == pytest.approx(200)
    assert report.step_error_pct == pytest.approx(25.0)


# Bidirectional Dijkstra

@pytest.mark.parametrize("seed", range(5))
def test_bidirectional_matches_networkx(seed):
    G = make_campus_like_graph(seed)
    nodes = list(G.nodes)
    rng = random.Random(200 + seed)
    for _ in range(20):
        s, t = rng.sample(nodes, 2)
        result = bidirectional_dijkstra(G, s, t)
        expected = nx.shortest_path_length(G, s, t, weight="length")
        assert result.distance_m == pytest.approx(expected)
        assert is_valid_route(G, result.path, s, t)
        assert path_length_m(G, result.path) == pytest.approx(result.distance_m)


def test_bidirectional_same_start_and_goal():
    G = make_campus_like_graph(1)
    node = next(iter(G.nodes))
    result = bidirectional_dijkstra(G, node, node)
    assert result.path == [node] and result.distance_m == 0.0


def test_dijkstra_all_reverse_gives_distances_to_target():
    G = make_campus_like_graph(2)
    target = list(G.nodes)[-1]
    to_target = dijkstra_all(G, target, reverse=True)[0]
    expected = nx.shortest_path_length(G.reverse(copy=False), target, weight="length")
    for node, d in expected.items():
        assert to_target[node] == pytest.approx(d)


# Step-goal searches

STEP_GOAL_SEARCHES = {
    "via_point": lambda G, s, t, m: step_goal_via_point(G, s, t, m),
    "a_star": lambda G, s, t, m: step_goal_a_star(G, s, t, m, weight=1.5),
    "a_star_straight": lambda G, s, t, m: step_goal_a_star(
        G, s, t, m, weight=1.5, heuristic="straight"),
}


# Mean error allowed per method. The straight-line heuristic is much
# weaker for step goals (it is also 4-14% off on the real campus map).
# The A* search never revisits a node, so on some routes the shortest
# walk that meets the goal is much longer than the goal itself.
MAX_MEAN_ERROR = {"via_point": 0.05, "a_star": 0.10, "a_star_straight": 0.25}


@pytest.mark.parametrize("name", STEP_GOAL_SEARCHES)
def test_step_goal_routes_are_valid_and_close(name):
    G = make_campus_like_graph(4, rows=16, cols=16)
    nodes = list(G.nodes)
    rng = random.Random(4)
    errors = []
    for _ in range(15):
        s, t = rng.sample(nodes, 2)
        shortest = nx.shortest_path_length(G, s, t, weight="length")
        target = shortest * rng.uniform(1.3, 2.5)
        result = STEP_GOAL_SEARCHES[name](G, s, t, target)
        assert result.path is not None
        assert is_valid_route(G, result.path, s, t)
        assert path_length_m(G, result.path) == pytest.approx(result.distance_m)
        errors.append(abs(result.distance_m - target) / target)
    assert sum(errors) / len(errors) < MAX_MEAN_ERROR[name]


@pytest.mark.parametrize("name", STEP_GOAL_SEARCHES)
def test_short_goal_returns_a_route_at_least_shortest(name):
    # A goal shorter than the shortest route can only be met by walking
    # at least the shortest route.
    G = make_campus_like_graph(5)
    s, t = list(G.nodes)[0], list(G.nodes)[-1]
    shortest = nx.shortest_path_length(G, s, t, weight="length")
    result = STEP_GOAL_SEARCHES[name](G, s, t, shortest / 2)
    assert is_valid_route(G, result.path, s, t)
    assert result.distance_m >= shortest - 1e-9


def test_via_point_short_goal_returns_exact_shortest():
    G = make_campus_like_graph(5)
    s, t = list(G.nodes)[0], list(G.nodes)[-1]
    shortest = nx.shortest_path_length(G, s, t, weight="length")
    assert step_goal_via_point(G, s, t, shortest / 2).distance_m == pytest.approx(shortest)


def test_a_star_step_goal_meets_the_minimum():
    G = make_campus_like_graph(6, rows=16, cols=16)
    nodes = list(G.nodes)
    rng = random.Random(6)
    for _ in range(15):
        s, t = rng.sample(nodes, 2)
        target = nx.shortest_path_length(G, s, t, weight="length") * 1.8
        result = step_goal_a_star(G, s, t, target)
        assert result.distance_m >= target - 1e-9


def test_a_star_loop_walk():
    G = make_campus_like_graph(8)
    node = list(G.nodes)[40]
    result = step_goal_a_star(G, node, node, 1500.0)
    assert is_valid_route(G, result.path, node, node)
    assert result.distance_m >= 1500.0
