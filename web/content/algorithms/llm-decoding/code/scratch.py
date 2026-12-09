"""Decoding from scratch: temperature, top-k and top-p over a toy bigram model."""

import numpy as np

CORPUS = "the cat sat on the mat . the cat ate the fish . the dog sat on the rug . the dog ate the bone ."
tokens = CORPUS.split()
vocab = sorted(set(tokens))
idx = {w: i for i, w in enumerate(vocab)}

counts = np.full((len(vocab), len(vocab)), 0.1)  # add-0.1 smoothing
for a, b in zip(tokens, tokens[1:]):
    counts[idx[a], idx[b]] += 1
logits = np.log(counts / counts.sum(axis=1, keepdims=True))


def softmax(z, temperature=1.0):
    z = z / max(temperature, 1e-6)
    e = np.exp(z - z.max())
    return e / e.sum()


def top_k(p, k):
    keep = np.argsort(-p, kind="stable")[:k]
    out = np.zeros_like(p)
    out[keep] = p[keep]
    return out / out.sum()


def top_p(p, threshold):
    order = np.argsort(-p, kind="stable")
    cum = np.cumsum(p[order])
    cutoff = int(np.searchsorted(cum, threshold - 1e-12)) + 1
    out = np.zeros_like(p)
    out[order[:cutoff]] = p[order[:cutoff]]
    return out / out.sum()


def entropy(p):
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def generate(start="the", n=12, temperature=1.0, k=0, p=1.0, greedy=False, seed=0):
    rng = np.random.default_rng(seed)
    out = [idx[start]]
    for _ in range(n):
        probs = softmax(logits[out[-1]], temperature)
        if k:
            probs = top_k(probs, k)
        if p < 1.0:
            probs = top_p(probs, p)
        out.append(int(probs.argmax()) if greedy else int(rng.choice(len(vocab), p=probs)))
    return " ".join(vocab[i] for i in out)


base = softmax(logits[idx["the"]])
assert abs(base.sum() - 1) < 1e-9
assert entropy(softmax(logits[idx["the"]], 0.3)) < entropy(base) < entropy(softmax(logits[idx["the"]], 3.0))
assert (top_k(base, 2) > 0).sum() == 2
assert generate(greedy=True, seed=1) == generate(greedy=True, seed=99)  # greedy ignores the seed
print(generate(greedy=True))
print(generate(temperature=1.0, seed=3))
print(generate(temperature=1.0, p=0.8, seed=3))
