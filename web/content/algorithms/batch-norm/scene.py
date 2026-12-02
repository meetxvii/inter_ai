"""Explainer for batch normalization. Render: ./run.sh render batch-norm"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Axes, Create, FadeIn, FadeOut, Scene, Text, Transform


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class Renormalize(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Batch normalization", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        axes = Axes(x_range=[-6, 10], y_range=[0, 0.5], x_length=11, y_length=3.2, axis_config={"color": style.RULE, "include_tip": False}).shift(DOWN * 0.2)
        bell = lambda mu, sd, color: axes.plot(lambda x: np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)), x_range=[-6, 10], color=color, stroke_width=4)
        curve = bell(0, 1, style.POSITIVE)
        cap = caption("A layer's activations over one mini-batch")
        self.play(Create(axes), Create(curve), FadeIn(cap))
        new = caption("Deeper in an untamed network they drift and spread out", style.NEGATIVE)
        self.play(FadeOut(cap), FadeIn(new), Transform(curve, bell(4.5, 2.4, style.NEGATIVE)), run_time=2)
        cap = new
        self.wait(1)
        new = caption("Batch norm: subtract the batch mean, divide by the batch spread", style.POSITIVE)
        self.play(FadeOut(cap), FadeIn(new), Transform(curve, bell(0, 1, style.POSITIVE)), run_time=2)
        cap = new
        self.wait(1)
        new = caption("Then a learned scale γ and shift β let the network pick the range it wants")
        self.play(FadeOut(cap), FadeIn(new), Transform(curve, bell(1, 1.5, style.POSITIVE)), run_time=1.5)
        self.wait(2.5)
