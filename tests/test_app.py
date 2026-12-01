"""Part D checks: the UI server answers route requests correctly.
Uses a hand-built graph and no downloads.

Run from the repository root:  python3 -m pytest -q
"""

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import networkx as nx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import app  # noqa: E402
from common import path_length_m  # noqa: E402
from test_part_a import make_campus_like_graph  # noqa: E402


@pytest.fixture(scope="module")
def server():
    G = make_campus_like_graph(9, rows=14, cols=14)
    srv, campus = app.make_server(G, port=0, offline=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield G, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def post(url, body):
    req = urllib.request.Request(url + "/api/route", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def place(G, n):
    return {"lat": G.nodes[n]["y"], "lon": G.nodes[n]["x"]}


def test_info_and_page(server):
    G, url = server
    info = json.load(urllib.request.urlopen(url + "/api/info"))
    assert info["nodes"] == G.number_of_nodes()
    assert len(info["boundary"]) >= 3 and info["network"]
    page = urllib.request.urlopen(url + "/").read().decode()
    assert "TrekTech" in page


def test_shortest_route_matches_networkx(server):
    G, url = server
    s, t = list(G.nodes)[0], list(G.nodes)[-1]
    status, data = post(url, {"start": place(G, s), "goal": place(G, t), "model": "dijkstra"})
    assert status == 200
    route = data["routes"][0]
    expected = nx.shortest_path_length(G, s, t, weight="length")
    assert route["distance_m"] == pytest.approx(expected, abs=0.01)
    assert route["explored_forward"]
    assert route["coords"][0] == pytest.approx([G.nodes[s]["y"], G.nodes[s]["x"]], abs=1e-6)


def test_compare_step_goal(server):
    G, url = server
    s, t = list(G.nodes)[0], list(G.nodes)[-1]
    status, data = post(url, {"start": place(G, s), "goal": place(G, t),
                              "steps": 3000, "compare": True, "weight": 1.5})
    assert status == 200
    assert [r["key"] for r in data["routes"]] == list(app.STEP_MODELS)
    for r in data["routes"]:
        assert r["found"] and "step_error_pct" in r


@pytest.mark.parametrize("body, message", [
    ({"goal": None}, "Choose a start point"),
    ({"start": {"lat": 10.0, "lon": 10.0}}, "outside the Texas Tech campus"),
    ({"steps": "lots"}, "must be a number"),
    ({"steps": 50}, "between"),
    ({"model": "teleport"}, "doesn't match"),
])
def test_bad_requests_explain_the_problem(server, body, message):
    G, url = server
    s, t = list(G.nodes)[0], list(G.nodes)[-1]
    request = {"start": place(G, s), "goal": place(G, t), **body}
    if body.get("goal", "keep") is None:
        request = {"goal": place(G, t)}
    status, data = post(url, request)
    assert status == 400
    assert message in data["error"]


def test_tracing_graph_does_not_change_results():
    G = make_campus_like_graph(10)
    s, t = list(G.nodes)[0], list(G.nodes)[-1]
    for key, (_, fn) in {**app.SHORTEST_MODELS, **app.STEP_MODELS}.items():
        plain = fn(G, s, t, 2500.0, 1.5)
        traced = fn(app.TracingGraph(G), s, t, 2500.0, 1.5)
        assert plain.path == traced.path, key
        assert path_length_m(G, plain.path) == pytest.approx(plain.distance_m)
