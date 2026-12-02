"""Explainer for value iteration. Render: ./run.sh render mdp-value-iteration"""

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, FadeIn, FadeOut, Scene, Square, Text, VGroup

GRID = ["....G", ".#.#.", "....X", "S...."]


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class ValueFlow(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Value flows backwards", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        R, C, size = len(GRID), len(GRID[0]), 1.0
        pos = lambda r, c: [(c - C / 2 + 0.5) * size, (R / 2 - r - 0.5) * size + 0.3, 0]
        V = [[0.0] * C for _ in range(R)]
        squares = {}
        group = VGroup()
        for r in range(R):
            for c in range(C):
                ch = GRID[r][c]
                sq = Square(size, stroke_color=style.RULE, fill_color=style.FOREGROUND if ch == "#" else style.BACKGROUND, fill_opacity=1)
                sq.move_to(pos(r, c))
                squares[(r, c)] = sq
                group.add(sq)
                if ch in "GX":
                    group.add(Text("+1" if ch == "G" else "−1", font=style.FONT, color=style.FOREGROUND).scale(0.4).move_to(pos(r, c)))
        self.play(FadeIn(group))
        cap = caption("Each sweep: every square takes its best move's reward + discounted next value")
        self.play(FadeIn(cap))
        for sweep in range(7):
            new = [[0.0] * C for _ in range(R)]
            for r in range(R):
                for c in range(C):
                    if GRID[r][c] in "GX#":
                        continue
                    best = -9
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < R and 0 <= nc < C and GRID[nr][nc] != "#":
                            val = {"G": 1, "X": -1}.get(GRID[nr][nc], -0.04 + 0.9 * V[nr][nc])
                            best = max(best, val)
                    new[r][c] = best
            V = new
            anims = []
            for (r, c), sq in squares.items():
                v = V[r][c]
                if GRID[r][c] not in "GX#" and v != 0:
                    anims.append(sq.animate.set_fill(style.POSITIVE if v > 0 else style.NEGATIVE, opacity=min(1, abs(v)) * 0.8))
            if anims:
                self.play(*anims, run_time=0.6)
        self.play(FadeOut(cap), FadeIn(caption("Once nothing changes, act greedily: step toward your best neighbour")))
        self.wait(2.5)
