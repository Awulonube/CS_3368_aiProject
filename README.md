# TrekTech: Step-Goal Walking Routes at Texas Tech

CS 3368 Introduction to Artificial Intelligence, Texas Tech University
Team FollowThru: Ebun Olowolayemo and Emmanuel Ojo

## Overview

Map apps give you the shortest route. TrekTech finds walking routes across the Texas Tech campus that match a **step goal**, so students can get their steps in between classes.

The campus walking network comes from OpenStreetMap (3,275 points and 9,840 paths). We compare AI search algorithms on it:

| Search | What it does | Who |
|---|---|---|
| Weighted A* | Shortest route, guided by straight-line distance to the goal | Ebun |
| Step-goal Weighted A* | Shortest walk that reaches the step goal | Ebun |
| Dijkstra | Shortest route (baseline) | Emmanuel |
| Bidirectional Dijkstra | Shortest route, searching from both ends at once | Emmanuel |
| Via-point step goal | Picks a midpoint so the route length matches the step goal | Emmanuel |

Steps are estimated from distance with an average stride of 0.76 m (you can change it).

## Run it on your computer

You need Python 3.10 or newer.

**1. Download the project**

```bash
git clone https://github.com/Awulonube/CS_3368_aiProject.git
cd CS_3368_aiProject
```

**2. Create a virtual environment and turn it on**

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

**3. Install the requirements**

```bash
pip install -r requirements.txt
```

**4. Run the parts you want**

| Command | What you get |
|---|---|
| `python3 app.py` | Web app. Open http://127.0.0.1:8000, pick a start and end on campus, add a step goal, compare the searches |
| `python3 emmanuel/emmanuel.py --steps 3000` | Dijkstra and bidirectional Dijkstra, plus a 3,000-step route, with a map plot |
| `python3 ebun/ebun.py --steps 3000` | Weighted A*, plus a 3,000-step route, with a map plot |
| `python3 compare_models.py` | Runs every search on 100 campus routes and saves the results to `results/` (about 30 seconds) |

The campus map is already in `data/`, so nothing needs to be downloaded. Close a plot window to get your terminal back, and press Ctrl+C to stop the web app.

Useful options: `--weight 2.0` (Weighted A*), `--stride 0.8` or `--height-cm 175` (step length), `--no-plot` (skip the map).

## Results (100 campus routes)

| Search | Shortest route found | Avg. nodes expanded | Avg. runtime |
|---|---|---|---|
| Dijkstra | 100/100 | 1,666 | 4.9 ms |
| Bidirectional Dijkstra | 100/100 | 1,057 | 3.8 ms |
| A* (w = 1.0) | 100/100 | 511 | 2.0 ms |
| Weighted A* (w = 1.5) | 2.4% longer on average | 247 | 0.9 ms |

| Step-goal search | Avg. error from step goal | Within 5% of goal |
|---|---|---|
| Via-point | 0.39% | 98/100 |
| Step-goal Weighted A* (w = 1.5) | 1.21% | 98/100 |

Full tables, raw data and charts are in [`results/`](results/summary.md).

## Project structure

```
CS_3368_aiProject/
├── app.py              web app server
├── ui/index.html       web app page (campus map and controls)
├── common.py           shared code: map loading, distances, steps
├── ebun/ebun.py        Weighted A* and step-goal Weighted A*
├── emmanuel/emmanuel.py  Dijkstra, bidirectional Dijkstra, via-point
├── compare_models.py   runs all searches on 100 routes
├── results/            comparison tables, raw data and charts
├── data/               campus map, building names, campus outline
└── requirements.txt
```

Map data © OpenStreetMap contributors.
