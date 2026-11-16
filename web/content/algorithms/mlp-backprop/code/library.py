"""The same MLP in PyTorch: autograd runs the backward pass for you."""

import torch
from sklearn.datasets import make_moons
from torch import nn

torch.manual_seed(0)
X, y = make_moons(n_samples=400, noise=0.1, random_state=0)
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)

model = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1))  # outputs logits
loss_fn = nn.BCEWithLogitsLoss()  # sigmoid + cross-entropy, numerically stable
optimizer = torch.optim.SGD(model.parameters(), lr=0.5, weight_decay=1e-4)  # weight_decay = L2

for epoch in range(150):
    order = torch.randperm(len(X))
    for start in range(0, len(X), 32):
        idx = order[start:start + 32]
        loss = loss_fn(model(X[idx]).squeeze(1), y[idx])
        optimizer.zero_grad()
        loss.backward()  # backprop: fills .grad on every parameter
        optimizer.step()  # w ← w − lr · grad

with torch.no_grad():
    accuracy = ((model(X).squeeze(1) > 0) == y.bool()).float().mean().item()
print(f"train accuracy {accuracy:.1%}")
assert accuracy > 0.95
