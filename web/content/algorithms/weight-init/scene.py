"""Explainer for weight initialization. Render: ./run.sh render weight-init"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, FadeIn, FadeOut, Rectangle, Scene, Text, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


def bars(factor, color):
    group, v = VGroup(), 1.0
    for k in range(12):
        h = float(np.clip(v * 0.8, 0.03, 3.2))
        group.add(Rectangle(width=0.4, height=h, fill_color=color, fill_opacity=0.85, stroke_width=0).move_to([-4.4 + k * 0.8, -1.8 + h / 2, 0]))
        v *= factor
    return group


class SignalScale(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Signal size through 12 layers", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        cap = caption("Weights slightly too small: each layer shrinks the signal, and it vanishes", style.NEGATIVE)
        b = bars(0.6, style.NEGATIVE)
        self.play(FadeIn(cap), FadeIn(b, lag_ratio=0.15), run_time=2)
        self.wait(1)
        new = caption("Slightly too large: it grows every layer and explodes", style.NEGATIVE)
        b2 = bars(1.35, style.NEGATIVE)
        self.play(FadeOut(cap), FadeIn(new), FadeOut(b), FadeIn(b2, lag_ratio=0.15), run_time=2)
        cap = new
        self.wait(1)
        new = caption("Variance 1/n (Xavier), or 2/n for ReLU (He): every layer keeps its scale", style.POSITIVE)
        b3 = bars(1.0, style.POSITIVE)
        self.play(FadeOut(cap), FadeIn(new), FadeOut(b2), FadeIn(b3, lag_ratio=0.15), run_time=2)
        self.wait(2.5)
