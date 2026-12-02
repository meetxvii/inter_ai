"""Explainer for loss functions. Render: ./run.sh render loss-functions"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Axes, Create, Dot, FadeIn, FadeOut, Line, Scene, Text, ValueTracker, always_redraw


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class OutlierPull(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Which mistakes hurt most", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        axes = Axes(x_range=[0, 10], y_range=[0, 1], x_length=10, y_length=0.6, axis_config={"color": style.RULE, "include_tip": False}).shift(DOWN * 0.4)
        base = np.array([1.0, 1.2, 0.9, 1.1, 1.3, 0.8, 1.0])
        out = ValueTracker(2.0)
        dots = always_redraw(lambda: Dot(axes.c2p(out.get_value(), 0.5), radius=0.1, color=style.FOREGROUND))
        self.play(Create(axes), *[FadeIn(Dot(axes.c2p(v, 0.5), radius=0.1, color=style.FOREGROUND)) for v in base], FadeIn(dots))

        def marker(value_fn, color, label, dy):
            return always_redraw(
                lambda: Text(label, font=style.FONT, color=color).scale(0.35).next_to(axes.c2p(value_fn(), 0.5), UP, buff=0.3 + dy)
            )

        mean = lambda: (base.sum() + out.get_value()) / (len(base) + 1)
        median = lambda: float(np.median(np.r_[base, out.get_value()]))
        mean_line = always_redraw(lambda: Line(axes.c2p(mean(), 0), axes.c2p(mean(), 1.4), color=style.NEGATIVE, stroke_width=4))
        median_line = always_redraw(lambda: Line(axes.c2p(median(), 0), axes.c2p(median(), 1.4), color=style.POSITIVE, stroke_width=4))
        cap = caption("Best single guess: squared error picks the mean (orange), absolute error the median (blue)")
        self.play(Create(mean_line), Create(median_line), FadeIn(marker(mean, style.NEGATIVE, "MSE", 0.9)), FadeIn(marker(median, style.POSITIVE, "MAE", 0.3)), FadeIn(cap))
        self.wait(1)
        new = caption("Drag one point far away: the squared penalty pulls the mean after it")
        self.play(FadeOut(cap), FadeIn(new))
        self.play(out.animate.set_value(9.5), run_time=3)
        self.wait(1)
        self.play(FadeOut(new), FadeIn(caption("The median barely moves. Choose the loss for the errors you can live with.")))
        self.wait(2.5)
