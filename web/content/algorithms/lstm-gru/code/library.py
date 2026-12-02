"""PyTorch: how much gradient reaches the first input of a 100-step sequence, at initialisation.

Gates only protect memory when they're set to remember: an LSTM with a large forget-gate
bias carries the gradient across 100 steps; with bias 0 (or a plain RNN/GRU) it vanishes.
"""

import torch
from torch import nn

T, hidden = 100, 16


def gradient_at_first_input(make_cell, seeds=range(3)):
    total = 0.0
    for seed in seeds:
        torch.manual_seed(seed)
        cell = make_cell()
        x = (torch.randn(32, T, 4) * 0.5).requires_grad_(True)
        out, _ = cell(x)
        out[:, -1].sum().backward()  # gradient of the last output w.r.t. every input
        total += x.grad[:, 0].norm().item()
    return total / len(seeds)


def lstm_with_forget_bias(bias):
    def make():
        lstm = nn.LSTM(4, hidden, batch_first=True)
        for name, p in lstm.named_parameters():
            if "bias" in name:  # PyTorch has two bias vectors (input and hidden); gate order is i, f, g, o
                p.data.zero_()
                p.data[hidden : 2 * hidden].fill_(bias / 2)
        return lstm

    return make


results = {
    "RNN": gradient_at_first_input(lambda: nn.RNN(4, hidden, batch_first=True)),
    "GRU": gradient_at_first_input(lambda: nn.GRU(4, hidden, batch_first=True)),
    "LSTM, forget bias 0": gradient_at_first_input(lstm_with_forget_bias(0)),
    "LSTM, forget bias 3": gradient_at_first_input(lstm_with_forget_bias(3)),
}
for name, g in results.items():
    print(f"{name:20s} gradient reaching step 1: {g:.1e}")
assert results["LSTM, forget bias 3"] > 1e6 * max(results["RNN"], results["LSTM, forget bias 0"])
