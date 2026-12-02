"""Explainer for activation functions. Render: ./run.sh render activation-functions"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, RIGHT, UP, Axes, Create, FadeIn, FadeOut, Rectangle, Scene, Text, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class VanishingProduct(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Slopes multiply on the way back", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        axes = Axes(x_range=[-5, 5], y_range=[-0.1, 1.1], x_length=6, y_length=2.6, axis_config={"color": style.RULE, "include_tip": False}).shift(UP * 1.2 + LEFT * 2.6)
        sig = axes.plot(lambda z: 1 / (1 + np.exp(-z)), color=style.POSITIVE, stroke_width=4)
        dsig = axes.plot(lambda z: np.exp(-z) / (1 + np.exp(-z)) ** 2, color=style.NEGATIVE, stroke_width=4)
        cap = caption("Sigmoid (blue) and its slope (orange): the slope never exceeds 0.25")
        self.play(Create(axes), Create(sig), FadeIn(cap))
        self.play(Create(dsig))
        self.wait(1.5)
        bars = VGroup()
        value = 1.0
        for k in range(10):
            value *= 0.25
            h = max(0.02, value * 2.2)
            bars.add(Rectangle(width=0.32, height=h, fill_color=style.NEGATIVE, fill_opacity=0.9, stroke_width=0).move_to([1.1 + k * 0.5, -1.6 + h / 2, 0]))
        new = caption("Back through ten sigmoid layers: 0.25 × 0.25 × … ≈ one millionth", style.NEGATIVE)
        self.play(FadeOut(cap), FadeIn(new))
        cap = new
        self.play(FadeIn(bars, lag_ratio=0.2), run_time=2.5)
        self.wait(1)
        new = caption("ReLU's slope is exactly 1 for positive inputs, so the signal survives")
        self.play(FadeOut(cap), FadeIn(new))
        relu_bars = VGroup(*[Rectangle(width=0.32, height=2.2, fill_color=style.POSITIVE, fill_opacity=0.5, stroke_width=0).move_to([1.1 + k * 0.5, -1.6 + 1.1, 0]) for k in range(10)])
        self.play(FadeIn(relu_bars, lag_ratio=0.1), FadeOut(bars), run_time=2)
        self.wait(2.5)
