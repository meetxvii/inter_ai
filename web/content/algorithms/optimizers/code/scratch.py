"""SGD, momentum and Adam from scratch on an ill-conditioned quadratic (a ravine)."""

import numpy as np


def grad(p):  # f(x, y) = 0.05 x² + 2 y²
    return np.array([0.1 * p[0], 4.0 * p[1]])


def loss(p):
    return 0.05 * p[0] ** 2 + 2 * p[1] ** 2


start, lr, steps = np.array([-2.8, 1.2]), 0.2, 100

p = start.copy()  # plain SGD
for _ in range(steps):
    p -= lr * grad(p)
sgd = loss(p)

p, v = start.copy(), np.zeros(2)  # momentum
for _ in range(steps):
    v = 0.9 * v + grad(p)
    p -= lr * v
momentum = loss(p)

p, m, s = start.copy(), np.zeros(2), np.zeros(2)  # Adam
for t in range(1, steps + 1):
    g = grad(p)
    m = 0.9 * m + 0.1 * g
    s = 0.999 * s + 0.001 * g**2
    p -= 0.1 * (m / (1 - 0.9**t)) / (np.sqrt(s / (1 - 0.999**t)) + 1e-8)
adam = loss(p)

print(f"after {steps} steps: SGD {sgd:.2e}, momentum {momentum:.2e}, Adam {adam:.2e}")
assert momentum < sgd
