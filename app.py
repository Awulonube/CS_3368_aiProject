"""TrekTech web UI: pick a start and an end on the Texas Tech campus,
optionally a step goal, and see the route each algorithm finds.

Run from the repository root, then open the printed address:
    python3 app.py            # http://127.0.0.1:8000
    python3 app.py --port 8080

Uses only the Python standard library plus this project's code: the
map is drawn from the campus walking graph itself, so it works offline.
On the first run with OSMnx installed and internet access, campus
building names and the campus outline are downloaded once and saved in
data/ (buildings.csv, campus_boundary.json).
"""

import argparse
import csv
import json
import math
import re
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "emmanuel"))
sys.path.insert(0, str(ROOT / "ebun"))

from common import (  # noqa: E402
    DATA_DIR,
    DEFAULT_STRIDE_M,
    PLACE_NAME,
    distance_to_steps,
    great_circle_m,
    load_campus_graph,
    path_length_m,
    repeated_length_m,
    steps_to_distance,
    stride_from_height,
)
from emmanuel import bidirectional_dijkstra, dijkstra, step_goal_via_point  # noqa: E402
from ebun import step_goal_a_star, weighted_a_star  # noqa: E402

DOWNLOAD_TIMEOUT_S = 30   # per OpenStreetMap request; the app works without them

UI_DIR = ROOT / "ui"
BUILDINGS_FILE = DATA_DIR / "buildings.csv"
BOUNDARY_FILE = DATA_DIR / "campus_boundary.json"
WALKING_SPEED_M_PER_MIN = 80  # about 3 mph
MAX_STEP_GOAL = 30_000


# Models the UI can run. Each takes (graph, start, goal, target_m, weight).

SHORTEST_MODELS = {
    "dijkstra": ("Dijkstra", lambda G, s, t, m, w: dijkstra(G, s, t)),
    "bidirectional": ("Bidirectional Dijkstra",
                      lambda G, s, t, m, w: bidirectional_dijkstra(G, s, t)),
    "astar": ("A* (w=1.0)", lambda G, s, t, m, w: weighted_a_star(G, s, t, weight=1.0)),
    "weighted_astar": ("Weighted A*",
                       lambda G, s, t, m, w: weighted_a_star(G, s, t, weight=w)),
}
STEP_MODELS = {
    "via_point": ("Via-point (Dijkstra)",
                  lambda G, s, t, m, w: step_goal_via_point(G, s, t, m)),
    "step_astar": ("Step-goal Weighted A*",
                   lambda G, s, t, m, w: step_goal_a_star(G, s, t, m, weight=w)),
    "step_astar_straight": ("Step-goal A* (straight-line)",
                            lambda G, s, t, m, w: step_goal_a_star(
                                G, s, t, m, weight=w, heuristic="straight")),
}


class TracingGraph:
    """Wraps a graph and records every node whose neighbors are looked
    up, i.e. every node an algorithm expands. Forward lookups
    (neighbors/successors) and backward lookups (predecessors) are kept
    apart, so bidirectional and backward searches can be drawn."""

    def __init__(self, graph):
        self._graph = graph
        self.forward = []
        self.backward = []

    def neighbors(self, node):
        self.forward.append(node)
        return self._graph.neighbors(node)

    def successors(self, node):
        self.forward.append(node)
        return self._graph.successors(node)

    def predecessors(self, node):
        self.backward.append(node)
        return self._graph.predecessors(node)

    def __getitem__(self, key):
        return self._graph[key]

    def __getattr__(self, name):
        return getattr(self._graph, name)


# Campus data: walkway network, outline, buildings

def _edge_coords(data, u_xy, v_xy):
    """(lon, lat) points along an edge, using its curved geometry if any."""
    geom = data.get("geometry")
    if geom is None:
        return [u_xy, v_xy]
    if hasattr(geom, "coords"):  # shapely LineString (loaded by OSMnx)
        coords = [(float(x), float(y)) for x, y in geom.coords]
    else:  # WKT string (loaded by NetworkX)
        coords = [tuple(map(float, p.split()))
                  for p in re.findall(r"-?\d+\.?\d*\s+-?\d+\.?\d*", str(geom))]
    if not coords:
        return [u_xy, v_xy]
    # Make the geometry run from u to v
    first, last = coords[0], coords[-1]
    if ((first[0] - u_xy[0]) ** 2 + (first[1] - u_xy[1]) ** 2
            > (last[0] - u_xy[0]) ** 2 + (last[1] - u_xy[1]) ** 2):
        coords.reverse()
    return coords


def shortest_edge_data(G, u, v):
    if G.is_multigraph():
        return min(G[u][v].values(), key=lambda d: d["length"])
    return G[u][v]


def route_coords(G, path):
    """[[lat, lon], ...] following each edge's real shape."""
    points = []
    for u, v in zip(path, path[1:]):
        u_xy = (G.nodes[u]["x"], G.nodes[u]["y"])
        v_xy = (G.nodes[v]["x"], G.nodes[v]["y"])
        coords = _edge_coords(shortest_edge_data(G, u, v), u_xy, v_xy)
        if points:
            coords = coords[1:]
        points.extend([round(y, 6), round(x, 6)] for x, y in coords)
    if not points and path:
        n = G.nodes[path[0]]
        points = [[round(n["y"], 6), round(n["x"], 6)]]
    return points


def network_lines(G):
    """Every walkway once (either direction), as [[lat, lon], ...] lines."""
    seen = set()
    lines = []
    for u, v, data in G.edges(data=True):
        key = frozenset((u, v))
        if key in seen:
            continue
        seen.add(key)
        u_xy = (G.nodes[u]["x"], G.nodes[u]["y"])
        v_xy = (G.nodes[v]["x"], G.nodes[v]["y"])
        lines.append([[round(y, 6), round(x, 6)]
                      for x, y in _edge_coords(data, u_xy, v_xy)])
    return lines


def convex_hull(points):
    """Monotone-chain convex hull of (x, y) points."""
    pts = sorted(set(points))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _osmnx_for_download():
    import osmnx as ox
    ox.settings.requests_timeout = DOWNLOAD_TIMEOUT_S
    ox.settings.use_cache = True
    return ox


def campus_boundary(G, offline=False, download=True):
    """Campus outline as [[lat, lon], ...]: saved file, else OSMnx
    download (saved for next time), else the hull of the walkway graph.
    offline=True skips the file and the download (used by the tests)."""
    if offline:
        hull = convex_hull([(G.nodes[n]["x"], G.nodes[n]["y"]) for n in G.nodes])
        return [[round(y, 6), round(x, 6)] for x, y in hull], "outline of the walkway network"
    if BOUNDARY_FILE.exists():
        return json.loads(BOUNDARY_FILE.read_text()), "OpenStreetMap campus outline"
    try:
        if not download:
            raise RuntimeError("downloads turned off")
        print("Downloading the campus outline (one time, up to "
              f"{DOWNLOAD_TIMEOUT_S} s) ...", flush=True)
        ox = _osmnx_for_download()
        polygon = ox.geocode_to_gdf(PLACE_NAME).geometry.iloc[0]
        if polygon.geom_type == "MultiPolygon":
            polygon = max(polygon.geoms, key=lambda g: g.area)
        ring = [[round(y, 6), round(x, 6)] for x, y in polygon.exterior.coords]
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        BOUNDARY_FILE.write_text(json.dumps(ring))
        return ring, "OpenStreetMap campus outline"
    except Exception as e:  # no OSMnx, no internet, ...
        print(f"Campus outline not downloaded ({e.__class__.__name__}); "
              "using the outline of the walkway network instead.")
    hull = convex_hull([(G.nodes[n]["x"], G.nodes[n]["y"]) for n in G.nodes])
    return [[round(y, 6), round(x, 6)] for x, y in hull], "outline of the walkway network"


def campus_buildings(offline=False, download=True):
    """Named campus buildings: saved CSV, else OSMnx download (saved)."""
    if offline:
        return []
    if BUILDINGS_FILE.exists():
        with open(BUILDINGS_FILE, newline="") as f:
            return [{"name": r["name"], "lat": float(r["lat"]), "lon": float(r["lon"])}
                    for r in csv.DictReader(f)]
    try:
        if not download:
            raise RuntimeError("downloads turned off")
        print("Downloading campus building names (one time, up to "
              f"{DOWNLOAD_TIMEOUT_S} s) ...", flush=True)
        ox = _osmnx_for_download()
        features = ox.features_from_place(PLACE_NAME, tags={"building": True})
        if "name" not in features.columns:
            raise ValueError("no building names in the download")
        found = {}
        for name, geom in zip(features["name"], features.geometry):
            if not isinstance(name, str) or not name.strip() or name in found:
                continue
            point = geom.representative_point()
            found[name.strip()] = (round(point.y, 6), round(point.x, 6))
        buildings = [{"name": n, "lat": lat, "lon": lon}
                     for n, (lat, lon) in sorted(found.items())]
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(BUILDINGS_FILE, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["name", "lat", "lon"])
            writer.writeheader()
            writer.writerows(buildings)
        print(f"Saved {len(buildings)} campus buildings to {BUILDINGS_FILE}")
        return buildings
    except Exception as e:
        print(f"Building names not downloaded ({e.__class__.__name__}: {e}).\n"
              "  You can still pick points on the map. To skip this download "
              "next time: python3 app.py --no-download")
        return []


def point_in_polygon(lat, lon, ring):
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        yi, xi = ring[i]
        yj, xj = ring[j]
        if (yi > lat) != (yj > lat):
            x_cross = (xj - xi) * (lat - yi) / (yj - yi) + xi
            if lon < x_cross:
                inside = not inside
        j = i
    return inside


def distance_to_ring_m(lat, lon, ring):
    """Approximate meters from a point to the nearest edge of the outline."""
    k = 111_320
    kx = k * math.cos(math.radians(lat))
    best = float("inf")
    for (ay, ax), (by, bx) in zip(ring, ring[1:] + ring[:1]):
        # work in local meters around the point
        x1, y1 = (ax - lon) * kx, (ay - lat) * k
        x2, y2 = (bx - lon) * kx, (by - lat) * k
        dx, dy = x2 - x1, y2 - y1
        t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, -(x1 * dx + y1 * dy) / (dx * dx + dy * dy)))
        best = min(best, math.hypot(x1 + t * dx, y1 + t * dy))
    return best


ON_CAMPUS_TOLERANCE_M = 25


def on_campus(lat, lon, ring):
    return (point_in_polygon(lat, lon, ring)
            or distance_to_ring_m(lat, lon, ring) <= ON_CAMPUS_TOLERANCE_M)


class Campus:
    def __init__(self, G, offline=False, download=True):
        self.G = G
        self.boundary, self.boundary_source = campus_boundary(G, offline, download)
        self.buildings = campus_buildings(offline, download)
        self.network = network_lines(G)
        self._node_xy = [(n, G.nodes[n]["y"], G.nodes[n]["x"]) for n in G.nodes]
        lat0 = sum(p[1] for p in self._node_xy) / len(self._node_xy)
        self._cos = math.cos(math.radians(lat0))

    def nearest_node(self, lat, lon):
        node, ny, nx_ = min(
            self._node_xy,
            key=lambda p: (p[1] - lat) ** 2 + ((p[2] - lon) * self._cos) ** 2)
        return node, great_circle_m(lat, lon, ny, nx_)

    def info(self):
        return {
            "boundary": self.boundary,
            "boundary_source": self.boundary_source,
            "buildings": self.buildings,
            "network": self.network,
            "nodes": self.G.number_of_nodes(),
            "edges": self.G.number_of_edges(),
            "default_stride_m": DEFAULT_STRIDE_M,
            "walking_speed_m_per_min": WALKING_SPEED_M_PER_MIN,
            "shortest_models": {k: v[0] for k, v in SHORTEST_MODELS.items()},
            "step_models": {k: v[0] for k, v in STEP_MODELS.items()},
        }


# Route requests

class RequestError(ValueError):
    pass


def _number(body, key, low, high, default=None):
    value = body.get(key, default)
    if value in (None, ""):
        return default
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise RequestError(f"{key.replace('_', ' ').capitalize()} must be a number.")
    if not low <= value <= high:
        raise RequestError(
            f"{key.replace('_', ' ').capitalize()} must be between {low:g} and {high:g}.")
    return value


def _place(campus, body, key, label):
    place = body.get(key) or {}
    try:
        lat, lon = float(place["lat"]), float(place["lon"])
    except (KeyError, TypeError, ValueError):
        raise RequestError(f"Choose a {label} point: pick a building or click the map.")
    if not on_campus(lat, lon, campus.boundary):
        raise RequestError(
            f"The {label} point is outside the Texas Tech campus. "
            "Pick a spot inside the outline.")
    node, snap_m = campus.nearest_node(lat, lon)
    return node, snap_m


def run_model(G, name, fn, start, goal, target_m, weight, stride_m, step_goal):
    result = fn(G, start, goal, target_m, weight)   # timed run, no tracing
    tracer = TracingGraph(G)
    fn(tracer, start, goal, target_m, weight)       # same search, recorded

    entry = {
        "model": name,
        "found": result.path is not None,
        "runtime_ms": round(result.runtime_s * 1000, 3),
        "nodes_expanded": result.nodes_expanded,
        "max_frontier": result.max_frontier,
        "explored_forward": sorted({(round(G.nodes[n]["y"], 6), round(G.nodes[n]["x"], 6))
                                    for n in tracer.forward}),
        "explored_backward": sorted({(round(G.nodes[n]["y"], 6), round(G.nodes[n]["x"], 6))
                                     for n in tracer.backward}),
    }
    if result.path is not None:
        distance = path_length_m(G, result.path)
        steps = distance_to_steps(distance, stride_m)
        entry.update({
            "coords": route_coords(G, result.path),
            "distance_m": round(distance, 2),
            "steps": round(steps),
            "minutes": round(distance / WALKING_SPEED_M_PER_MIN, 1),
            "repeated_m": round(repeated_length_m(G, result.path), 1),
        })
        if step_goal:
            entry["step_error"] = round(steps - step_goal)
            entry["step_error_pct"] = round(100 * (steps - step_goal) / step_goal, 2)
    return entry


def plan_route(campus, body):
    G = campus.G
    start, start_snap = _place(campus, body, "start", "start")
    goal, goal_snap = _place(campus, body, "goal", "end")

    weight = _number(body, "weight", 1.0, 5.0, default=1.5)
    step_goal = _number(body, "steps", 100, MAX_STEP_GOAL, default=None)
    stride_m = _number(body, "stride_m", 0.3, 1.5, default=None)
    height_cm = _number(body, "height_cm", 100, 230, default=None)
    if stride_m is None:
        stride_m = stride_from_height(height_cm) if height_cm else DEFAULT_STRIDE_M

    if start == goal and not step_goal:
        raise RequestError(
            "Start and end are the same spot. Move one of them, or set a step "
            "goal to get a loop walk.")

    models = STEP_MODELS if step_goal else SHORTEST_MODELS
    if body.get("compare"):
        chosen = list(models)
    else:
        key = body.get("model") or next(iter(models))
        if key not in models:
            raise RequestError("That search method doesn't match this kind of route.")
        chosen = [key]

    target_m = steps_to_distance(step_goal, stride_m) if step_goal else None
    shortest = dijkstra(G, start, goal).distance_m
    routes = []
    for key in chosen:
        label, fn = models[key]
        if key in ("weighted_astar", "step_astar", "step_astar_straight"):
            label = f"{label} (w={weight:g})"
        entry = run_model(G, label, fn, start, goal, target_m, weight, stride_m, step_goal)
        entry["key"] = key
        routes.append(entry)

    return {
        "start": {"lat": G.nodes[start]["y"], "lon": G.nodes[start]["x"],
                  "snap_m": round(start_snap, 1)},
        "goal": {"lat": G.nodes[goal]["y"], "lon": G.nodes[goal]["x"],
                 "snap_m": round(goal_snap, 1)},
        "stride_m": round(stride_m, 3),
        "step_goal": step_goal,
        "shortest_m": round(shortest, 2) if shortest is not None else None,
        "shortest_steps": round(distance_to_steps(shortest, stride_m)) if shortest else None,
        "routes": routes,
    }


# HTTP server

class Handler(BaseHTTPRequestHandler):
    campus = None
    info_json = None

    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass

    def _send(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, payload):
        self._send(status, json.dumps(payload).encode(), "application/json")

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/info":
            self._send(HTTPStatus.OK, self.info_json, "application/json")
        elif path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, (UI_DIR / "index.html").read_bytes(),
                       "text/html; charset=utf-8")
        else:
            self._json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    def do_POST(self):
        if self.path != "/api/route":
            self._json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
            return
        try:
            length = min(int(self.headers.get("Content-Length", 0)), 100_000)
            body = json.loads(self.rfile.read(length) or b"{}")
            started = time.perf_counter()
            result = plan_route(self.campus, body)
            result["server_ms"] = round((time.perf_counter() - started) * 1000, 1)
            self._json(HTTPStatus.OK, result)
        except RequestError as e:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
        except json.JSONDecodeError:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "The request wasn't valid JSON."})
        except Exception as e:  # show the problem instead of hanging the page
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR,
                       {"error": f"The route search failed: {e.__class__.__name__}: {e}"})


def make_server(G, host="127.0.0.1", port=8000, offline=False, download=True):
    campus = Campus(G, offline, download)
    Handler.campus = campus
    Handler.info_json = json.dumps(campus.info()).encode()
    return ThreadingHTTPServer((host, port), Handler), campus


def main():
    parser = argparse.ArgumentParser(description="TrekTech campus route UI")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-download", action="store_true",
                        help="don't download building names or the campus outline")
    args = parser.parse_args()

    G = load_campus_graph()
    server, campus = make_server(G, args.host, args.port, download=not args.no_download)
    print(f"{len(campus.buildings)} named buildings; campus outline: {campus.boundary_source}")
    print(f"\nTrekTech is running at http://{args.host}:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
