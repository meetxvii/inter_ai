"""Explainer for optimizers. Render: ./run.sh render optimizers"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Create, Ellipse, FadeIn, FadeOut, Scene, Text, VGroup, VMobject


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


def path(points, color):
    m = VMobject(color=color, stroke_width=4)
    m.set_points_as_corners([[x * 1.8, y * 1.8, 0] for x, y in points])
    return m


class RavineRace(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Momentum in a narrow valley", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        rings = VGroup(*[Ellipse(width=2 * 1.8 * np.sqrt(c / 0.05), height=2 * 1.8 * np.sqrt(c / 2), color=style.RULE) for c in (0.02, 0.1, 0.25, 0.45)])
        self.play(Create(rings), run_time=1.2)
        grad = lambda p: np.array([0.1 * p[0], 4 * p[1]])
        sgd, p = [], np.array([-2.8, 0.9])
        for _ in range(30):
            sgd.append(p.copy())
            p = p - 0.45 * grad(p)
        mom, p, v = [], np.array([-2.8, 0.9]), np.zeros(2)
        for _ in range(30):
            mom.append(p.copy())
            v = 0.8 * v + grad(p)
            p = p - 0.12 * v
        cap = caption("Plain gradient descent: the slope points across the valley, so it bounces", style.NEGATIVE)
        self.play(FadeIn(cap))
        self.play(Create(path(sgd, style.NEGATIVE)), run_time=3)
        new = caption("Momentum: the bounces cancel, the push along the valley adds up", style.POSITIVE)
        self.play(FadeOut(cap), FadeIn(new))
        self.play(Create(path(mom, style.POSITIVE)), run_time=3)
        self.wait(2.5)
