"""Explainer for Naive Bayes. Render: ./run.sh render naive-bayes"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Axes, Create, DashedLine, Dot, FadeIn, FadeOut, Scene, Text, ValueTracker, VGroup, always_redraw


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.5)


def gauss(x, mu, s):
    return np.exp(-0.5 * ((x - mu) / s) ** 2) / (s * np.sqrt(2 * np.pi))


class BayesRule(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Bayes’ rule with two bumps", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        axes = Axes(x_range=[-4, 4], y_range=[0, 0.45], x_length=9, y_length=3.6, axis_config={"color": style.RULE, "include_tip": False}).shift(UP * 0.3)
        prior0 = ValueTracker(0.5)
        bump0 = always_redraw(lambda: axes.plot(lambda x: prior0.get_value() * 2 * 0.4 * gauss(x, -1.2, 0.9), x_range=[-4, 4], color=style.NEGATIVE, stroke_width=4))
        bump1 = always_redraw(lambda: axes.plot(lambda x: (1 - prior0.get_value()) * 2 * 0.4 * gauss(x, 1.0, 1.1), x_range=[-4, 4], color=style.POSITIVE, stroke_width=4))
        self.play(Create(axes), run_time=1)
        cap = caption("Each class gets a bell curve: how typical each value is for that class")
        self.play(Create(bump0), Create(bump1), FadeIn(cap), run_time=2)
        self.wait(1.5)

        q = 0.1
        qline = DashedLine(axes.c2p(q, 0), axes.c2p(q, 0.42), color=style.FOREGROUND)
        heights = always_redraw(
            lambda: VGroup(
                Dot(axes.c2p(q, prior0.get_value() * 0.8 * gauss(q, -1.2, 0.9)), color=style.NEGATIVE, radius=0.09),
                Dot(axes.c2p(q, (1 - prior0.get_value()) * 0.8 * gauss(q, 1.0, 1.1)), color=style.POSITIVE, radius=0.09),
            )
        )

        def share():
            a = prior0.get_value() * gauss(q, -1.2, 0.9)
            b = (1 - prior0.get_value()) * gauss(q, 1.0, 1.1)
            return b / (a + b)

        readout = always_redraw(
            lambda: Text(f"P(blue | x) = {share():.2f}", font=style.FONT, color=style.POSITIVE if share() > 0.5 else style.NEGATIVE)
            .scale(0.45)
            .next_to(axes.c2p(q, 0.42), UP, buff=0.12)
        )
        new = caption("A new value arrives: compare the two heights at that point")
        self.play(Create(qline), FadeIn(heights), FadeIn(readout), FadeOut(cap), FadeIn(new))
        cap = new
        self.wait(2)
        new = caption("Heights are prior × likelihood. Their share of the total is the posterior.")
        self.play(FadeOut(cap), FadeIn(new))
        cap = new
        self.wait(1.5)
        new = caption("Make orange more common overall (a bigger prior) and the answer shifts")
        self.play(FadeOut(cap), FadeIn(new))
        cap = new
        self.play(prior0.animate.set_value(0.8), run_time=2.5)
        self.wait(1)
        new = caption("With many features, multiply one bump per feature: that's the naive assumption")
        self.play(FadeOut(cap), FadeIn(new))
        self.wait(3)
