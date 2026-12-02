"""Explainer for GANs. Render: ./run.sh render gan"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Axes, Create, FadeIn, FadeOut, Scene, Text, Transform


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class ForgerDetective(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("A forger and a detective", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        axes = Axes(x_range=[-4, 4], y_range=[0, 1.1], x_length=10, y_length=3.4, axis_config={"color": style.RULE, "include_tip": False}).shift(DOWN * 0.1)
        bell = lambda m, s: (lambda x: np.exp(-0.5 * ((x - m) / s) ** 2))
        real = axes.plot(bell(1, 0.5), color=style.FOREGROUND, stroke_width=4)
        fake = axes.plot(bell(-2, 0.8), color=style.POSITIVE, stroke_width=4)
        cap = caption("Real data (white) and the generator's first attempts (blue)")
        self.play(Create(axes), Create(real), Create(fake), FadeIn(cap))
        d = axes.plot(lambda x: 1 / (1 + np.exp(-2.5 * (x + 0.5))), color=style.NEGATIVE, stroke_width=3)
        new = caption("The detective learns where real data lives: its belief (orange) is high there", style.NEGATIVE)
        self.play(FadeOut(cap), FadeIn(new), Create(d))
        cap = new
        for m, s in ((-0.8, 0.7), (0.4, 0.6), (1.0, 0.5)):
            self.play(Transform(fake, axes.plot(bell(m, s), color=style.POSITIVE, stroke_width=4)), Transform(d, axes.plot(lambda x, m=m: 0.5 + 0.45 * np.tanh(1.5 * (x - m)) * (1 - min(1, abs(1 - m))), color=style.NEGATIVE, stroke_width=3)), run_time=1.2)
        new = caption("The forger follows the detective's gradient until fakes and real data match: D = ½ everywhere", style.POSITIVE)
        self.play(FadeOut(cap), FadeIn(new), Transform(d, axes.plot(lambda x: 0.5, color=style.NEGATIVE, stroke_width=3)))
        self.wait(2.5)
