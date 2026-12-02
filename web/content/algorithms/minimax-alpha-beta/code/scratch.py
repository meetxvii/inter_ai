"""Minimax with alpha-beta pruning for tic-tac-toe (negamax form), counting nodes."""

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def winner(b):
    for a, c, d in LINES:
        if b[a] != "." and b[a] == b[c] == b[d]:
            return b[a]
    return "draw" if "." not in b else None


def negamax(b, player, alpha, beta, counter, prune=True):
    counter[0] += 1
    w = winner(b)
    if w:
        return 0 if w == "draw" else (1 if w == player else -1)
    best = -2
    for i in [i for i, c in enumerate(b) if c == "."]:
        child = b[:i] + player + b[i + 1:]
        value = -negamax(child, "O" if player == "X" else "X", -beta, -alpha, counter, prune)
        best = max(best, value)
        alpha = max(alpha, value)
        if prune and alpha >= beta:
            break  # the opponent will never allow this line
    return best


for prune in (False, True):
    counter = [0]
    value = negamax("." * 9, "X", -2, 2, counter, prune)
    print(f"{'alpha-beta' if prune else 'plain minimax':13s} value {value:+d}, nodes visited {counter[0]:,}")

assert negamax("." * 9, "X", -2, 2, [0]) == 0  # perfect play is a draw
