"""Different losses, different answers: the best constant under MSE, MAE and Huber."""

import numpy as np

data = np.array([1.0, 1.2, 0.9, 1.1, 1.0, 8.0])  # one outlier
cs = np.linspace(-1, 9, 20001)
losses = {
    "MSE": lambda r: r**2,
    "MAE": lambda r: np.abs(r),
    "Huber(δ=1)": lambda r: np.where(np.abs(r) <= 1, 0.5 * r**2, np.abs(r) - 0.5),
}
best = {}
for name, L in losses.items():
    total = L(data[None, :] - cs[:, None]).sum(1)
    best[name] = cs[total.argmin()]
    print(f"{name:11s} best constant {best[name]:.3f}")

assert abs(best["MSE"] - data.mean()) < 1e-3
assert abs(best["MAE"] - np.median(data)) < 0.11
assert best["MAE"] < best["Huber(δ=1)"] < best["MSE"]
