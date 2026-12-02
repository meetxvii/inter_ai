"""REINFORCE with a baseline on a 1-D corridor: walk right to reach the goal."""

import numpy as np

rng = np.random.default_rng(0)
n_states, goal = 6, 5
theta = np.zeros((n_states, 2))  # logits for [left, right] in each state
lr, gamma, baseline = 0.1, 0.95, 0.0


def policy(s):
    p = np.exp(theta[s] - theta[s].max())
    return p / p.sum()


returns = []
for episode in range(500):
    s, traj = 0, []
    for t in range(30):
        a = rng.choice(2, p=policy(s))
        s2 = min(max(s + (1 if a else -1), 0), goal)
        r = 1.0 if s2 == goal else -0.05
        traj.append((s, a, r))
        s = s2
        if s == goal:
            break
    G, total = 0.0, sum(r for _, _, r in traj)
    for s, a, r in reversed(traj):
        G = r + gamma * G
        grad_log = -policy(s)
        grad_log[a] += 1  # ∇ log softmax
        theta[s] += lr * (G - baseline) * grad_log
    baseline = 0.9 * baseline + 0.1 * total
    returns.append(total)

print(f"mean return: first 50 episodes {np.mean(returns[:50]):.2f}, last 50 {np.mean(returns[-50:]):.2f}")
print("P(right) per state:", np.round([policy(s)[1] for s in range(goal)], 2))
assert np.mean(returns[-50:]) > np.mean(returns[:50])
