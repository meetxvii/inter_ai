"""PyTorch: dropout, weight decay (AdamW) and early stopping on a tiny noisy dataset."""

import torch
from sklearn.datasets import make_moons
from torch import nn

torch.manual_seed(0)
X, y = make_moons(n_samples=440, noise=0.3, random_state=0)
X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
Xtr, ytr, Xva, yva = X[:40], y[:40], X[40:], y[40:]  # only 40 training points


def train(dropout, weight_decay, patience=None, epochs=800):
    model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state, waited = float("inf"), None, 0
    for _ in range(epochs):
        model.train()  # dropout on
        opt.zero_grad()
        loss_fn(model(Xtr).squeeze(1), ytr).backward()
        opt.step()
        model.eval()  # dropout off
        with torch.no_grad():
            val = loss_fn(model(Xva).squeeze(1), yva).item()
        if val < best:
            best, best_state, waited = val, {k: v.clone() for k, v in model.state_dict().items()}, 0
        elif patience and (waited := waited + 1) >= patience:
            break
    if patience:
        model.load_state_dict(best_state)
    with torch.no_grad():
        return loss_fn(model(Xva).squeeze(1), yva).item()


plain = train(0.0, 0.0)
regularised = train(0.3, 0.05, patience=100)
print(f"validation loss: plain {plain:.3f}, dropout + weight decay + early stopping {regularised:.3f}")
assert regularised < plain
