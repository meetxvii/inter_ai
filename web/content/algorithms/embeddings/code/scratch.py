"""Skip-gram with negative sampling (word2vec) from scratch on a tiny corpus."""

import numpy as np

rng = np.random.default_rng(0)
topics = {
    "animal": (["cat", "dog", "horse", "cow"], ["eats", "runs", "sleeps"]),
    "colour": (["red", "blue", "green", "yellow"], ["paint", "bright", "shade"]),
    "number": (["one", "two", "three", "four"], ["count", "plus", "times"]),
}
corpus = []
for _ in range(400):
    nouns, verbs = topics[rng.choice(list(topics))]
    corpus.append([rng.choice(nouns), rng.choice(verbs), rng.choice(nouns)])
vocab = sorted({w for s in corpus for w in s})
idx = {w: i for i, w in enumerate(vocab)}
d, k, lr = 8, 4, 0.05
W = rng.normal(0, 0.1, (len(vocab), d))  # word vectors
C = rng.normal(0, 0.1, (len(vocab), d))  # context vectors
sig = lambda z: 1 / (1 + np.exp(-z))

for epoch in range(30):
    for s in corpus:
        for i, w in enumerate(s):
            for j in range(len(s)):
                if i == j:
                    continue
                wi, ci = idx[w], idx[s[j]]
                negs = rng.integers(len(vocab), size=k)
                targets = np.r_[ci, negs]
                labels = np.r_[1.0, np.zeros(k)]
                g = sig(C[targets] @ W[wi]) - labels  # logistic loss gradient
                gw = g @ C[targets]
                C[targets] -= lr * g[:, None] * W[wi]
                W[wi] -= lr * gw

unit = W / np.linalg.norm(W, axis=1, keepdims=True)
cos = lambda a, b: float(unit[idx[a]] @ unit[idx[b]])
print(f"cos(cat, dog) = {cos('cat', 'dog'):.2f}   cos(cat, red) = {cos('cat', 'red'):.2f}")
assert cos("cat", "dog") > cos("cat", "red") + 0.3
