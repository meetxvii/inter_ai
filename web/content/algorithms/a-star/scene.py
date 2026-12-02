"""Explainer for A*. Render: ./run.sh render a-star"""

import heapq

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, FadeIn, FadeOut, Scene, Square, Text, VGroup

COLS, ROWS = 16, 9
START, GOAL = (4, 2), (4, 13)
WALLS = {(r, 8) for r in range(1, 8)}


def search(use_h):
    h = (lambda n: abs(n[0] - GOAL[0]) + abs(n[1] - GOAL[1])) if use_h else (lambda n: 0)
    heap, g, order = [(h(START), 0, START)], {START: 0}, []
    while heap:
        _, cost, n = heapq.heappop(heap)
        if cost > g[n]:
            continue
        order.append(n)
        if n == GOAL:
            break
        for d in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            m = (n[0] + d[0], n[1] + d[1])
            if 0 <= m[0] < ROWS and 0 <= m[1] < COLS and m not in WALLS and cost + 1 < g.get(m, 1e9):
                g[m] = cost + 1
                heapq.heappush(heap, (cost + 1 + h(m), cost + 1, m))
    return order


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class FloodVsFocus(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Search with a sense of direction", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        size = 0.42
        cell = lambda r, c: [(c - COLS / 2 + 0.5) * size, (ROWS / 2 - r - 0.5) * size + 0.2, 0]
        grid = VGroup(*[Square(size, stroke_color=style.RULE, stroke_width=1, fill_color=style.FOREGROUND if (r, c) in WALLS else style.BACKGROUND, fill_opacity=1).move_to(cell(r, c)) for r in range(ROWS) for c in range(COLS)])
        marks = VGroup(*[Text(t, font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.35).move_to(cell(*p)) for t, p in (("S", START), ("G", GOAL))])
        self.play(FadeIn(grid), FadeIn(marks))
        for use_h, text, color in ((False, "Dijkstra: explores outward in every direction", style.NEGATIVE), (True, "A*: distance so far + estimated distance to go. It leans toward the goal", style.POSITIVE)):
            cap = caption(text, color)
            explored = VGroup(*[Square(size * 0.8, stroke_width=0, fill_color=color, fill_opacity=0.55).move_to(cell(*n)) for n in search(use_h)])
            self.play(FadeIn(cap), FadeIn(explored, lag_ratio=0.02), run_time=3)
            count = Text(f"{len(explored)} cells explored", font=style.FONT, color=color).scale(0.4).to_corner(UP + LEFT, buff=0.5).shift(DOWN * 0.6)
            self.play(FadeIn(count))
            self.wait(1.2)
            self.play(FadeOut(explored), FadeOut(cap), FadeOut(count))
        self.play(FadeIn(caption("Same shortest path, far less searching, as long as the estimate never overshoots")))
        self.wait(2.5)
