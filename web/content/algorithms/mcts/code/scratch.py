"""Monte Carlo tree search (UCT) for tic-tac-toe."""

import math
import random

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def winner(b):
    for a, c, d in LINES:
        if b[a] != "." and b[a] == b[c] == b[d]:
            return b[a]
    return "draw" if "." not in b else None


def to_move(b):
    return "O" if b.count("X") > b.count("O") else "X"


class Node:
    def __init__(self, board, parent=None, move=None):
        self.board, self.parent, self.move = board, parent, move
        self.children, self.visits, self.wins = [], 0, 0.0
        self.untried = [i for i, c in enumerate(board) if c == "."] if not winner(board) else []


def mcts(board, iterations, c=1.4, rng=random.Random(0)):
    root = Node(board)
    for _ in range(iterations):
        node = root
        while not node.untried and node.children:  # 1. select
            node = max(node.children, key=lambda ch: ch.wins / ch.visits + c * math.sqrt(math.log(node.visits) / ch.visits))
        if node.untried:  # 2. expand
            m = node.untried.pop(rng.randrange(len(node.untried)))
            child = Node(node.board[:m] + to_move(node.board) + node.board[m + 1:], node, m)
            node.children.append(child)
            node = child
        b = node.board  # 3. simulate
        while not winner(b):
            m = rng.choice([i for i, x in enumerate(b) if x == "."])
            b = b[:m] + to_move(b) + b[m + 1:]
        result = winner(b)
        while node:  # 4. backpropagate (credit from the view of the player who moved into node)
            node.visits += 1
            mover = "O" if to_move(node.board) == "X" else "X"
            node.wins += 1 if result == mover else 0.5 if result == "draw" else 0
            node = node.parent
    return max(root.children, key=lambda ch: ch.visits).move


print("O must block at square 1:", mcts("X.X.O....", 2000))
assert mcts("X.X.O....", 2000) == 1
assert mcts("XX.OO....", 500) == 2  # X wins in one
