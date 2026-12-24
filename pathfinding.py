"""Educational 4-connected grid search. Zero = obstacle; positive integer = entry cost."""
from __future__ import annotations

import argparse
import heapq
import itertools
import json
import math
import random
import statistics
import time
from collections import deque
from dataclasses import dataclass

Point = tuple[int, int]
Grid = list[list[int]]
ALGORITHMS = ("bfs", "dijkstra", "greedy", "astar")
NAMES = {"bfs": "BFS", "dijkstra": "Dijkstra", "greedy": "Greedy Best-First", "astar": "A*"}


@dataclass
class SearchResult:
    algorithm: str
    path: list[Point]
    cost: int | None
    steps: int | None
    expanded: list[Point]
    @property
    def found(self):
        return bool(self.path)

    def metrics(self):
        return {"algorithm": self.algorithm, "found": self.found,
                "steps": self.steps, "cost": self.cost, "expanded": len(self.expanded)}


def validate(grid: Grid, start: Point, goal: Point):
    if not grid or not grid[0] or any(len(row) != len(grid[0]) for row in grid):
        raise ValueError("Grid must be nonempty and rectangular.")
    if any(type(cost) is not int or cost < 0 for row in grid for cost in row):
        raise ValueError("Cell costs must be nonnegative integers.")
    for label, p in (("start", start), ("goal", goal)):
        if (len(p) != 2 or any(type(v) is not int for v in p)
                or not (0 <= p[0] < len(grid) and 0 <= p[1] < len(grid[0]))):
            raise ValueError(f"{label} must be a valid (row, column).")
        if grid[p[0]][p[1]] == 0:
            raise ValueError(f"{label} cannot be on an obstacle.")


def neighbors(grid: Grid, p: Point):
    """Fixed order makes tie handling reproducible."""
    r, c = p
    for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < len(grid) and 0 <= nc < len(grid[0]) and grid[nr][nc] > 0:
            yield nr, nc


def path_cost(grid: Grid, path: list[Point]):
    """Start is free; charge the cell entered at each step."""
    return sum(grid[r][c] for r, c in path[1:])


def reconstruct(parent, goal):
    path = [goal]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return list(reversed(path))


def search(grid: Grid, start: Point, goal: Point, algorithm: str) -> SearchResult:
    """BFS minimizes steps. Dijkstra and A* minimize weighted entry cost.
    Greedy Best-First uses only Manhattan heuristic and has no optimality guarantee.
    """
    validate(grid, start, goal)
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Choose one of: {', '.join(ALGORITHMS)}")

    parent = {start: None}
    expanded = []
    min_cost = min(v for row in grid for v in row if v > 0)

    def heuristic(p):
        # Lower bound because each 4-neighbor move costs at least min_cost.
        return min_cost * (abs(p[0] - goal[0]) + abs(p[1] - goal[1]))

    def success():
        path = reconstruct(parent, goal)
        return SearchResult(algorithm, path, path_cost(grid, path), len(path)-1, expanded)

    if algorithm == "bfs":
        queue = deque([start])
        while queue:
            current = queue.popleft()
            expanded.append(current)
            if current == goal:
                return success()
            for nxt in neighbors(grid, current):
                if nxt not in parent:
                    parent[nxt] = current
                    queue.append(nxt)
    elif algorithm == "greedy":
        counter = itertools.count()
        frontier = [(heuristic(start), next(counter), start)]
        while frontier:
            _, _, current = heapq.heappop(frontier)
            expanded.append(current)
            if current == goal:
                return success()
            for nxt in neighbors(grid, current):
                if nxt not in parent:
                    parent[nxt] = current
                    heapq.heappush(frontier, (heuristic(nxt), next(counter), nxt))
    else:
        # Uniform-cost search (Dijkstra, h=0) or A* (f=g+h).
        counter = itertools.count()
        best_g = {start: 0}
        frontier = [(heuristic(start) if algorithm == "astar" else 0,
                     next(counter), 0, start)]
        while frontier:
            _, _, g, current = heapq.heappop(frontier)
            if g != best_g.get(current):
                continue  # Ignore a stale entry after a cheaper route was discovered.
            expanded.append(current)
            if current == goal:
                return success()
            for nxt in neighbors(grid, current):
                new_g = g + grid[nxt[0]][nxt[1]]
                if new_g < best_g.get(nxt, math.inf):
                    best_g[nxt] = new_g
                    parent[nxt] = current
                    priority = new_g + (heuristic(nxt) if algorithm == "astar" else 0)
                    heapq.heappush(frontier, (priority, next(counter), new_g, nxt))

    return SearchResult(algorithm, [], None, None, expanded)


def fixed_scenarios():
    # Text art has a clear visual meaning: 0 obstacle, 1 normal, 5/8 slow terrain.
    open_grid = [[1]*12 for _ in range(12)]
    warehouse = [[1]*20 for _ in range(15)]
    for col in (4, 8, 12, 16):
        for row in range(2, 13):
            if (col, row) not in {(4,5),(8,10),(12,4),(16,11)}:
                warehouse[row][col] = 0
    for c in range(5,15):
        warehouse[7][c] = 5 if warehouse[7][c] else 0
    weighted = [[1]*9 for _ in range(5)]
    for c in range(1,8):
        weighted[2][c] = 8
    blocked = [[1]*9 for _ in range(9)]
    for r in range(9):
        blocked[r][4] = 0
    return [
        {"name":"open_floor","grid":open_grid,"start":(1,1),"goal":(10,10),"kind":"uniform"},
        {"name":"warehouse","grid":warehouse,"start":(7,1),"goal":(7,18),"kind":"weighted"},
        {"name":"expensive_shortcut","grid":weighted,"start":(2,0),"goal":(2,8),"kind":"weighted"},
        {"name":"unreachable","grid":blocked,"start":(4,1),"goal":(4,7),"kind":"blocked"},
    ]


def random_scenarios(seed=42, count=18):
    """Repeatable synthetic layouts; do not force connectivity or discard failures."""
    rng = random.Random(seed)
    records = []
    for i in range(count):
        size = (16, 24, 32)[i % 3]
        weighted = i % 2 == 1
        grid = []
        for _ in range(size):
            grid.append([0 if rng.random() < .20 else
                         (rng.choice([1,1,1,3,5]) if weighted else 1)
                         for _ in range(size)])
        start, goal = (0,0), (size-1,size-1)
        grid[0][0] = grid[-1][-1] = 1
        records.append({"name":f"random_{i+1:02d}","grid":grid,"start":start,"goal":goal,
                        "kind":"weighted" if weighted else "uniform"})
    return records


def benchmark(scenarios, repeats=5):
    """Median wall-time per algorithm including input validation. Excludes plotting."""
    if repeats < 1:
        raise ValueError("repeats must be positive.")
    rows = []
    for scenario in scenarios:
        grid, start, goal = scenario["grid"], scenario["start"], scenario["goal"]
        for algorithm in ALGORITHMS:
            timings = []
            for _ in range(repeats):
                t = time.perf_counter_ns()
                result = search(grid,start,goal,algorithm)
                timings.append((time.perf_counter_ns() - t) / 1e6)
            rows.append({"scenario":scenario["name"], "kind":scenario["kind"],
                         "rows":len(grid), "cols":len(grid[0]),
                         **result.metrics(), "median_ms":statistics.median(timings)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="warehouse",
                        choices=[s["name"] for s in fixed_scenarios()])
    parser.add_argument("--algorithm", default="astar", choices=ALGORITHMS)
    args=parser.parse_args()
    scenario=next(s for s in fixed_scenarios() if s["name"]==args.scenario)
    result=search(scenario["grid"],scenario["start"],scenario["goal"],args.algorithm)
    print(json.dumps({**result.metrics(),"scenario":args.scenario,"path":result.path},
                     indent=2))


if __name__ == "__main__":
    main()
