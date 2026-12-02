"""Explainer for linear regression. Render: ./run.sh render linear-regression"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Axes, Create, Dot, FadeIn, FadeOut, Line, Scene, Text, ValueTracker, VGroup, always_redraw


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.5)


class LeastSquares(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Least squares", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        axes = Axes(x_range=[-1.2, 1.2], y_range=[-1.4, 1.4], x_length=8, y_length=4.6, axis_config={"color": style.RULE, "include_tip": False}).shift(UP * 0.2)
        rng = np.random.default_rng(3)
        xs = np.linspace(-1, 1, 16) + rng.uniform(-0.04, 0.04, 16)
        ys = 0.8 * xs + 0.2 + rng.normal(0, 0.17, 16)
        dots = VGroup(*[Dot(axes.c2p(x, y), radius=0.06, color=style.FOREGROUND) for x, y in zip(xs, ys)])
        self.play(Create(axes), FadeIn(dots, lag_ratio=0.05), run_time=1.5)

        w = ValueTracker(-0.7)
        b = ValueTracker(-0.5)
        line = always_redraw(lambda: axes.plot(lambda x: w.get_value() * x + b.get_value(), x_range=[-1.15, 1.15], color=style.POSITIVE, stroke_width=4))
        residuals = always_redraw(
            lambda: VGroup(
                *[Line(axes.c2p(x, y), axes.c2p(x, w.get_value() * x + b.get_value()), color=style.NEGATIVE, stroke_width=3) for x, y in zip(xs, ys)]
            )
        )
        sse = always_redraw(
            lambda: Text(
                f"sum of squared residuals = {np.sum((w.get_value() * xs + b.get_value() - ys) ** 2):.2f}", font=style.FONT, color=style.NEGATIVE
            ).scale(0.4).to_corner(UP + LEFT, buff=0.5).shift(DOWN * 0.6)
        )
        cap = caption("A guess: every orange gap is an error")
        self.play(Create(line), Create(residuals), FadeIn(sse), FadeIn(cap), run_time=1.5)
        self.wait(1.5)

        new = caption("Squaring the gaps punishes big misses most")
        self.play(FadeOut(cap), FadeIn(new))
        cap = new
        self.play(w.animate.set_value(0.2), b.animate.set_value(0.05), run_time=3)
        new = caption("Least squares picks the line where that total is smallest")
        self.play(FadeOut(cap), FadeIn(new))
        cap = new
        w_star, b_star = np.polyfit(xs, ys, 1)
        self.play(w.animate.set_value(w_star), b.animate.set_value(b_star), run_time=3)
        self.wait(1)
        new = caption("Move it either way and the total goes up: this is the bottom of the bowl")
        self.play(FadeOut(cap), FadeIn(new))
        self.play(w.animate.set_value(w_star + 0.35), run_time=1.2)
        self.play(w.animate.set_value(w_star), run_time=1.2)
        self.wait(2)
