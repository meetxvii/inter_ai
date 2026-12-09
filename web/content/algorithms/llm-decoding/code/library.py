"""Decoding with PyTorch: the same shaping steps on a logits tensor."""

import torch

torch.manual_seed(0)
logits = torch.tensor([3.0, 2.0, 1.0, 0.0, -1.0])


def sample(logits, temperature=1.0, top_k=0, top_p=1.0):
    probs = torch.softmax(logits / temperature, dim=-1)
    if top_k:
        values, _ = torch.topk(probs, top_k)
        probs = torch.where(probs < values[-1], torch.zeros_like(probs), probs)
    if top_p < 1.0:
        sorted_p, order = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_p, dim=-1)
        drop = cum - sorted_p >= top_p  # drop tokens that start after the mass is reached
        probs[order[drop]] = 0.0
    probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1)), probs


_, p_hot = sample(logits, temperature=2.0)
_, p_cold = sample(logits, temperature=0.5)
assert p_cold[0] > p_hot[0]  # lower temperature concentrates mass on the top token
_, p_nucleus = sample(logits, top_p=0.8)
assert (p_nucleus > 0).sum() == 2  # 0.636 + 0.234 = 0.87 reaches 0.8 with two tokens
print(p_cold.tolist(), p_hot.tolist(), p_nucleus.tolist())
