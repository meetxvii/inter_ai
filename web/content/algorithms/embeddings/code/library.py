"""PyTorch: an embedding layer is a learned lookup table (here trained skip-gram style)."""

import torch
from torch import nn

torch.manual_seed(0)
groups = [["cat", "dog", "horse"], ["red", "blue", "green"], ["one", "two", "three"]]
vocab = [w for g in groups for w in g]
idx = {w: i for i, w in enumerate(vocab)}
pairs = torch.tensor([(idx[a], idx[b]) for g in groups for a in g for b in g if a != b] * 20)

emb, ctx = nn.Embedding(len(vocab), 4), nn.Embedding(len(vocab), 4)
opt = torch.optim.Adam(list(emb.parameters()) + list(ctx.parameters()), lr=0.05)
for step in range(200):
    neg = torch.randint(0, len(vocab), (len(pairs),))
    pos_score = (emb(pairs[:, 0]) * ctx(pairs[:, 1])).sum(1)
    neg_score = (emb(pairs[:, 0]) * ctx(neg)).sum(1)
    loss = -(nn.functional.logsigmoid(pos_score) + nn.functional.logsigmoid(-neg_score)).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

v = nn.functional.normalize(emb.weight.detach(), dim=1)
print(f"cos(cat, dog) = {(v[idx['cat']] @ v[idx['dog']]).item():.2f}, cos(cat, red) = {(v[idx['cat']] @ v[idx['red']]).item():.2f}")
assert v[idx["cat"]] @ v[idx["dog"]] > v[idx["cat"]] @ v[idx["red"]]
