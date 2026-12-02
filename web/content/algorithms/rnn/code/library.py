"""PyTorch nn.RNN on a toy task, with gradient clipping."""

import torch
from torch import nn

torch.manual_seed(0)
# Task: output the running sum of a noisy input sequence (needs memory of the past).
x = torch.randn(64, 20, 1)
y = x.cumsum(1) / 5

rnn, head = nn.RNN(1, 32, batch_first=True), nn.Linear(32, 1)
opt = torch.optim.Adam(list(rnn.parameters()) + list(head.parameters()), lr=0.01)
for step in range(300):
    out, _ = rnn(x)
    loss = nn.functional.mse_loss(head(out), y)
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(rnn.parameters(), 1.0)  # guard against exploding gradients
    opt.step()

print(f"running-sum MSE after training: {loss.item():.4f}")
assert loss.item() < 0.05
