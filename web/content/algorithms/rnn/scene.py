"""Explainer for RNNs. Render: ./run.sh render rnn"""

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Arrow, FadeIn, FadeOut, RoundedRectangle, Scene, Text, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class Unrolled(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Unrolled through time", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        xs = [-4.5 + i * 2.25 for i in range(5)]
        cells = VGroup(*[VGroup(RoundedRectangle(corner_radius=0.1, width=1.1, height=0.9, color=style.MUTED), Text("W", font=style.FONT, color=style.FOREGROUND).scale(0.45)).move_to([x, 0.5, 0]) for x in xs])
        inputs = VGroup(*[Text(f"x{t + 1}", font=style.FONT, color=style.SOFT).scale(0.4).move_to([x, -1.0, 0]) for t, x in enumerate(xs)])
        cap = caption("The same weights W process every step, passing a hidden state along")
        self.play(FadeIn(cells, lag_ratio=0.15), FadeIn(inputs), FadeIn(cap))
        for x in xs:
            self.play(FadeIn(Arrow([x, -0.8, 0], [x, 0.05, 0], color=style.RULE, buff=0)), run_time=0.15)
        for a, b in zip(xs, xs[1:]):
            self.play(FadeIn(Arrow([a + 0.55, 0.5, 0], [b - 0.55, 0.5, 0], color=style.POSITIVE, buff=0)), run_time=0.3)
        new = caption("Training: the gradient travels back through every step and shrinks each time", style.NEGATIVE)
        self.play(FadeOut(cap), FadeIn(new))
        for k, (a, b) in enumerate(reversed(list(zip(xs, xs[1:])))):
            self.play(FadeIn(Arrow([b - 0.55, 1.3, 0], [a + 0.55, 1.3, 0], color=style.NEGATIVE, stroke_width=8 * 0.55 ** k, buff=0)), run_time=0.4)
        self.play(FadeOut(new), FadeIn(caption("Early inputs barely influence learning: the vanishing gradient problem")))
        self.wait(2.5)
