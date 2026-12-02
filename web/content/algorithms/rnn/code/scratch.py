"""A vanilla RNN forward pass, and the gradient through time for different recurrent scales."""

import numpy as np

rng = np.random.default_rng(0)
n, T = 16, 50
Q, _ = np.linalg.qr(rng.normal(size=(n, n)))  # orthogonal: every singular value is 1
u = rng.normal(0, 1, n)

for rho in (0.6, 0.9, 1.1):
    W = rho * Q
    h, Js = np.zeros(n), []
    for t in range(T):
        z = W @ h + u * (1.0 if t == 0 else 0.0)
        h = np.tanh(z)
        Js.append(np.diag(1 - h**2) @ W)  # ∂h_t / ∂h_{t-1}
    G = np.eye(n)
    for J in reversed(Js[1:]):
        G = G @ J
    print(f"ρ = {rho}: ‖∂h_T/∂h_1‖ = {np.linalg.norm(G):.2e}")

assert np.linalg.norm(np.linalg.matrix_power(0.6 * Q, 49)) < 1e-9  # linear part alone vanishes like ρ^t
