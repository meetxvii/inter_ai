"""Explainer for logistic regression. Render: ./run.sh render logistic-regression"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Axes, Create, DashedLine, Dot, FadeIn, FadeOut, Scene, Text, VGroup, Write


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.5)


class SigmoidBoundary(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("From score to probability", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        axes = Axes(x_range=[-4, 4], y_range=[-0.1, 1.1], x_length=9, y_length=4, axis_config={"color": style.RULE, "include_tip": False}).shift(UP * 0.1)
        rng = np.random.default_rng(1)
        neg = rng.normal(-1.4, 0.8, 9)
        pos = rng.normal(1.4, 0.8, 9)
        dots0 = VGroup(*[Dot(axes.c2p(x, 0), radius=0.07, color=style.NEGATIVE) for x in neg])
        dots1 = VGroup(*[Dot(axes.c2p(x, 1), radius=0.07, color=style.POSITIVE) for x in pos])
        self.play(Create(axes), run_time=1)
        cap = caption("Each point gets a score z = w·x + b; labels are 0 (orange) or 1 (blue)")
        self.play(FadeIn(dots0), FadeIn(dots1), FadeIn(cap))
        self.wait(1.5)

        line = axes.plot(lambda z: 0.5 + 0.15 * z, x_range=[-3.3, 3.3], color=style.MUTED, stroke_width=3)
        new = caption("A straight line can't be a probability: it runs past 0 and 1")
        self.play(Create(line), FadeOut(cap), FadeIn(new))
        cap = new
        self.wait(1.5)
        sig = axes.plot(lambda z: 1 / (1 + np.exp(-2 * z)), x_range=[-4, 4], color=style.POSITIVE, stroke_width=4)
        new = caption("The sigmoid squashes any score into a probability between 0 and 1")
        self.play(line.animate.become(sig), FadeOut(cap), FadeIn(new), run_time=2)
        cap = new
        self.wait(1.5)

        half = DashedLine(axes.c2p(-4, 0.5), axes.c2p(4, 0.5), color=style.MUTED)
        boundary = DashedLine(axes.c2p(0, -0.1), axes.c2p(0, 1.1), color=style.FOREGROUND, stroke_width=4)
        label = Text("p = 0.5 where z = 0", font=style.FONT, color=style.FOREGROUND).scale(0.38).next_to(axes.c2p(0, 1.1), UP, buff=0.1)
        new = caption("Where the score is zero, p = 0.5: that's the decision boundary")
        self.play(Create(half), FadeOut(cap), FadeIn(new))
        cap = new
        self.play(Create(boundary), Write(label))
        self.wait(1.5)
        new = caption("Training pushes the curve until confident mistakes are rare (cross-entropy)")
        self.play(FadeOut(cap), FadeIn(new))
        self.wait(2.5)
