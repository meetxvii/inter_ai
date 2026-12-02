"""PyTorch optimizers on the same tiny problem."""

import torch

def run(make_opt, steps=100):
    p = torch.tensor([-2.8, 1.2], requires_grad=True)
    opt = make_opt([p])
    for _ in range(steps):
        opt.zero_grad()
        loss = 0.05 * p[0] ** 2 + 2 * p[1] ** 2
        loss.backward()
        opt.step()
    return (0.05 * p[0] ** 2 + 2 * p[1] ** 2).item()

results = {
    "SGD": run(lambda ps: torch.optim.SGD(ps, lr=0.2)),
    "SGD+momentum": run(lambda ps: torch.optim.SGD(ps, lr=0.2, momentum=0.9)),
    "Adam": run(lambda ps: torch.optim.Adam(ps, lr=0.1)),
    "AdamW": run(lambda ps: torch.optim.AdamW(ps, lr=0.1, weight_decay=0.01)),
}
for name, value in results.items():
    print(f"{name:13s} final loss {value:.2e}")
assert results["SGD+momentum"] < results["SGD"]
