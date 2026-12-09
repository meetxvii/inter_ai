"""Byte-pair encoding from scratch: learn merges, then tokenise new text."""

from collections import Counter

END = "_"  # word-boundary marker


def train(corpus: str, num_merges: int) -> list[tuple[str, str]]:
    words = Counter(corpus.lower().split())
    vocab = {tuple(w) + (END,): c for w, c in words.items()}
    merges: list[tuple[str, str]] = []
    for _ in range(num_merges):
        pairs: Counter = Counter()
        for symbols, count in vocab.items():
            for a, b in zip(symbols, symbols[1:]):
                pairs[(a, b)] += count
        if not pairs:
            break
        best, count = max(pairs.items(), key=lambda kv: (kv[1], [-ord(c) for c in "".join(kv[0])]))
        if count < 2:
            break
        merges.append(best)
        new_vocab = {}
        for symbols, c in vocab.items():
            out, i = [], 0
            while i < len(symbols):
                if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best:
                    out.append(symbols[i] + symbols[i + 1])
                    i += 2
                else:
                    out.append(symbols[i])
                    i += 1
            new_vocab[tuple(out)] = c
        vocab = new_vocab
    return merges


def encode(text: str, merges: list[tuple[str, str]]) -> list[str]:
    tokens: list[str] = []
    for word in text.lower().split():
        symbols = list(word) + [END]
        for a, b in merges:
            out, i = [], 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(symbols[i])
                    i += 1
            symbols = out
        tokens += symbols
    return tokens


corpus = "low low low low low lower lower newest newest newest newest newest newest widest widest widest"
merges = train(corpus, 10)
print("first merges:", merges[:3])
assert merges[0] == ("e", "s")  # 'es' occurs 9 times (newest + widest)

tokens = encode("lowest newest", merges)
print(tokens)
assert "".join(tokens).replace(END, " ").strip() == "lowest newest"  # lossless
assert len(encode("newest", merges)) < len(encode("newest", merges[:1]))  # more merges, fewer tokens
