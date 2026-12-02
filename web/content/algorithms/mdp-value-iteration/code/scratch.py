"""Value iteration on the classic 4×3 gridworld (Russell & Norvig)."""

import numpy as np

grid = ["...G", ".#.X", "S..."]
rows, cols = len(grid), len(grid[0])
moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # up, right, down, left
gamma, slip, step_cost = 1.0, 0.2, -0.04


def step(r, c, a):
    dr, dc = moves[a]
    nr, nc = r + dr, c + dc
    if not (0 <= nr < rows and 0 <= nc < cols) or grid[nr][nc] == "#":
        return r, c
    return nr, nc


def reward(r, c):
    return {"G": 1.0, "X": -1.0}.get(grid[r][c], step_cost)


V = np.zeros((rows, cols))
for sweep in range(1000):
    new = V.copy()
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] in "GX#":
                continue
            q = []
            for a in range(4):
                outcomes = [(1 - slip, step(r, c, a)), (slip / 2, step(r, c, (a + 1) % 4)), (slip / 2, step(r, c, (a + 3) % 4))]
                q.append(sum(p * (reward(*s) + (gamma * V[s] if grid[s[0]][s[1]] not in "GX" else 0)) for p, s in outcomes))
            new[r, c] = max(q)
    if np.max(np.abs(new - V)) < 1e-6:
        break
    V = new

print(f"converged after {sweep} sweeps")
print(np.round(V, 3))
# Russell & Norvig count the step reward for being *in* a square and report 0.705 for the start.
# Here it's collected on *entering* the next square, which shifts every value up by 0.04.
print(f"start square: {V[2, 0]:.3f} (textbook convention: {V[2, 0] - 0.04:.3f})")
assert abs(V[2, 0] - 0.04 - 0.705) < 0.01
