"""A* on a grid with a binary heap (heapq)."""

import heapq

grid = [
    "S...............",
    "................",
    "......#.........",
    "......#.........",
    "......#........G",
    "................",
]
rows, cols = len(grid), len(grid[0])
start = next((r, c) for r in range(rows) for c in range(cols) if grid[r][c] == "S")
goal = next((r, c) for r in range(rows) for c in range(cols) if grid[r][c] == "G")


def astar(h):
    open_heap = [(h(start), 0, start)]
    g = {start: 0}
    expanded = 0
    while open_heap:
        f, cost, node = heapq.heappop(open_heap)
        if cost > g[node]:
            continue  # stale entry
        expanded += 1
        if node == goal:
            return cost, expanded
        r, c = node
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != "#":
                if cost + 1 < g.get((nr, nc), float("inf")):
                    g[(nr, nc)] = cost + 1
                    heapq.heappush(open_heap, (cost + 1 + h((nr, nc)), cost + 1, (nr, nc)))
    return None, expanded


manhattan = lambda n: abs(n[0] - goal[0]) + abs(n[1] - goal[1])
for name, h in [("Dijkstra (h=0)", lambda n: 0), ("A* Manhattan", manhattan)]:
    cost, expanded = astar(h)
    print(f"{name:15s} path length {cost}, expanded {expanded} nodes")
assert astar(manhattan)[0] is not None  # the goal is reachable
assert astar(manhattan)[0] == astar(lambda n: 0)[0]
assert astar(manhattan)[1] < astar(lambda n: 0)[1]  # the heuristic saves work
