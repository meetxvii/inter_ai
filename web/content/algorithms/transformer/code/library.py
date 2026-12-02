"""PyTorch: a tiny decoder-style Transformer with nn.TransformerEncoder + a causal mask."""

import math

import torch
from torch import nn

torch.manual_seed(0)
vocab, d, n = 50, 32, 10
embed = nn.Embedding(vocab, d)
layer = nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=4 * d, batch_first=True, norm_first=True)
blocks = nn.TransformerEncoder(layer, num_layers=2)
head = nn.Linear(d, vocab)

pos = torch.arange(n)[:, None]
i = torch.arange(d)[None, :]
pe = torch.where(i % 2 == 0, torch.sin(pos / 10000 ** (2 * (i // 2) / d)), torch.cos(pos / 10000 ** (2 * (i // 2) / d)))

tokens = torch.randint(0, vocab, (2, n))
mask = nn.Transformer.generate_square_subsequent_mask(n)
logits = head(blocks(embed(tokens) * math.sqrt(d) + pe, mask=mask, is_causal=True))
print("next-token logits:", tuple(logits.shape), "parameters:", sum(p.numel() for p in blocks.parameters()))
assert logits.shape == (2, n, vocab)
