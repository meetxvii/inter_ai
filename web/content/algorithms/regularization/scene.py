"""Explainer for regularization. Render: ./run.sh render regularization"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Axes, Create, Dot, FadeIn, FadeOut, Scene, Text, Transform, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class TameTheWiggle(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Overfitting, tamed", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        axes = Axes(x_range=[-1, 1], y_range=[-1.6, 1.6], x_length=8, y_length=4.2, axis_config={"color": style.RULE, "include_tip": False}).shift(DOWN * 0.1)
        rng = np.random.default_rng(1)
        x = np.sort(rng.uniform(-0.95, 0.95, 14))
        y = np.sin(3 * x) + rng.normal(0, 0.25, 14)
        dots = VGroup(*[Dot(axes.c2p(a, b), radius=0.07, color=style.FOREGROUND) for a, b in zip(x, y)])
        self.play(Create(axes), FadeIn(dots))
        X = np.vander(x, 13, increasing=True)
        fit = lambda lam: np.linalg.solve(X.T @ X + lam * np.eye(13), X.T @ y)
        curve = lambda w, color: axes.plot(lambda t: float(np.clip(np.vander([t], 13, increasing=True) @ w, -1.6, 1.6)[0]), x_range=[-0.97, 0.97], color=color, stroke_width=4)
        wild = curve(fit(1e-9), style.NEGATIVE)
        cap = caption("Too flexible: the curve threads every noisy point (overfitting)", style.NEGATIVE)
        self.play(Create(wild), FadeIn(cap), run_time=2)
        self.wait(1)
        new = caption("Penalise large weights (L2), drop units (dropout), or stop early: the wiggles go", style.POSITIVE)
        self.play(FadeOut(cap), FadeIn(new), Transform(wild, curve(fit(1e-2), style.POSITIVE)), run_time=2.5)
        self.wait(2.5)
