"""Tabular Q-learning on a small deterministic gridworld."""

import numpy as np

grid = ["S..#....", "..##.##.", "........", ".##.#..G"]
rows, cols = len(grid), len(grid[0])
moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]
rng = np.random.default_rng(0)
Q = np.zeros((rows, cols, 4))
alpha, gamma, eps = 0.5, 0.95, 0.2
start = (0, 0)


def step(s, a):
    r, c = s[0] + moves[a][0], s[1] + moves[a][1]
    if not (0 <= r < rows and 0 <= c < cols) or grid[r][c] == "#":
        r, c = s
    done = grid[r][c] == "G"
    return (r, c), (1.0 if done else -0.01), done


for episode in range(500):
    s = start
    for t in range(200):
        a = rng.integers(4) if rng.random() < eps else int(np.argmax(Q[s]))
        s2, reward, done = step(s, a)
        target = reward + (0 if done else gamma * Q[s2].max())
        Q[s][a] += alpha * (target - Q[s][a])  # temporal-difference update
        s = s2
        if done:
            break

s, path = start, [start]
for _ in range(50):
    s, _, done = step(s, int(np.argmax(Q[s])))
    path.append(s)
    if done:
        break
print(f"greedy path reaches the goal in {len(path) - 1} steps")
assert grid[path[-1][0]][path[-1][1]] == "G"
