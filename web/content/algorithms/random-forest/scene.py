"""Explainer for random forests. Render: ./run.sh render random-forest"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Create, Dot, FadeIn, FadeOut, Rectangle, Scene, Text, VGroup, VMobject


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


def staircase(origin, size, ys, color, width=4):
    """A step-shaped boundary across a panel: one height per vertical strip."""
    pts = []
    strips = len(ys)
    for i, h in enumerate(ys):
        x0 = origin[0] - size / 2 + size * i / strips
        x1 = origin[0] - size / 2 + size * (i + 1) / strips
        y = origin[1] + h * size / 2
        pts += [[x0, y, 0], [x1, y, 0]]
    line = VMobject(color=color, stroke_width=width)
    line.set_points_as_corners(pts)
    return line


class Bagging(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Bagging", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        rng = np.random.default_rng(5)
        truth = np.sin(np.linspace(-2, 2, 8)) * 0.5
        centres = [np.array([-4.2, 0.9, 0]), np.array([-1.4, 0.9, 0]), np.array([1.4, 0.9, 0])]
        size = 2.3
        panels, stairs = VGroup(), []
        cap = caption("Three trees, each trained on a different bootstrap sample of the data")
        self.play(FadeIn(cap))
        for c in centres:
            panel = Rectangle(width=size, height=size, color=style.RULE).move_to(c)
            dots = VGroup(*[Dot([c[0] + rng.uniform(-1, 1) * size / 2.2, c[1] + rng.uniform(-1, 1) * size / 2.2, 0], radius=0.04, color=style.MUTED) for _ in range(14)])
            ys = truth + rng.normal(0, 0.28, len(truth))
            stairs.append(ys)
            panels.add(panel)
            self.play(Create(panel), FadeIn(dots), Create(staircase(c, size, ys, style.FOREGROUND, 3)), run_time=1)
        self.wait(1)
        new = caption("Each one is jagged and a little wrong, in its own way")
        self.play(FadeOut(cap), FadeIn(new))
        cap = new
        self.wait(1.5)

        c = np.array([4.4, 0.9, 0])
        final = Rectangle(width=size, height=size, color=style.FOREGROUND).move_to(c)
        label = Text("average", font=style.FONT, color=style.POSITIVE).scale(0.4).next_to(final, UP, buff=0.12)
        avg = np.mean(stairs, axis=0)
        new = caption("Averaging their votes cancels much of the noise: lower variance, same bias", style.POSITIVE)
        self.play(FadeOut(cap), FadeIn(new), Create(final), FadeIn(label))
        cap = new
        ghost = VGroup(*[staircase(c, size, ys, style.MUTED, 1.5) for ys in stairs])
        self.play(FadeIn(ghost))
        self.play(Create(staircase(c, size, avg, style.POSITIVE, 5)), run_time=1.5)
        self.wait(1.5)
        new = caption("Random features per split keep the trees from all agreeing, so averaging helps more")
        self.play(FadeOut(cap), FadeIn(new))
        self.wait(3)
