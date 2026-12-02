"""Explainer for k-nearest neighbours. Render: ./run.sh render knn"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Circle, Create, Dot, FadeIn, FadeOut, Line, Scene, Text, Transform, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.5)


class NeighboursVote(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Neighbours vote", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        rng = np.random.default_rng(7)
        blue = rng.normal([1.2, 0.6], 0.7, (14, 2))
        orange = rng.normal([-1.2, -0.3], 0.7, (14, 2))
        # hand-placed points near the query so the vote flips as k grows
        blue = np.r_[blue, [[0.32, 0.12]]]
        orange = np.r_[orange, [[-0.35, 0.25], [-0.15, -0.42]]]
        pts = [(p, style.POSITIVE, 1) for p in blue] + [(p, style.NEGATIVE, 0) for p in orange]
        dots = VGroup(*[Dot([p[0], p[1] + 0.2, 0], radius=0.08, color=c) for p, c, _ in pts])
        self.play(FadeIn(dots, lag_ratio=0.03), run_time=1.5)

        q = np.array([0.0, 0.2])
        query = Circle(radius=0.13, color=style.FOREGROUND, stroke_width=4).move_to([q[0], q[1], 0])
        cap = caption("A new point arrives. Which class is it?")
        self.play(Create(query), FadeIn(cap))
        self.wait(1)

        order = sorted(range(len(pts)), key=lambda i: np.hypot(*(pts[i][0] + [0, 0.2] - q)))
        ring = Circle(radius=0.01, color=style.MUTED, stroke_width=2).move_to(query)
        links = VGroup()
        self.add(ring)
        for k in (1, 3, 5):
            r = np.hypot(*(pts[order[k - 1]][0] + [0, 0.2] - q)) + 0.12
            new_links = VGroup(*[Line([q[0], q[1], 0], [pts[i][0][0], pts[i][0][1] + 0.2, 0], color=style.FOREGROUND, stroke_width=2) for i in order[:k]])
            ones = sum(pts[i][2] for i in order[:k])
            winner = "blue" if ones * 2 > k else "orange"
            new = caption(f"k = {k}: {ones} blue vs {k - ones} orange, so the point is {winner}", style.POSITIVE if winner == "blue" else style.NEGATIVE)
            self.play(
                Transform(ring, Circle(radius=r, color=style.MUTED, stroke_width=2).move_to(query)),
                Transform(links, new_links),
                FadeOut(cap),
                FadeIn(new),
                run_time=1.5,
            )
            cap = new
            self.wait(2)
        new = caption("Small k follows every noisy point; large k smooths things over. Pick k by validation.")
        self.play(FadeOut(cap), FadeIn(new))
        self.wait(3)
