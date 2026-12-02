"""Explainer for residual networks. Render: ./run.sh render resnet"""

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Arrow, ArcBetweenPoints, FadeIn, FadeOut, RoundedRectangle, Scene, Text, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class Shortcut(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("The gradient takes the shortcut", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        xs = [-5 + i * 2 for i in range(6)]
        blocks = VGroup(*[RoundedRectangle(corner_radius=0.1, width=1.2, height=0.8, color=style.MUTED).move_to([x, 0.6, 0]) for x in xs])
        self.play(FadeIn(blocks))
        cap = caption("Plain stack: the gradient is multiplied by each layer's slope and fades", style.NEGATIVE)
        self.play(FadeIn(cap))
        for k, x in enumerate(reversed(xs[1:])):
            self.play(FadeIn(Arrow([x - 0.6, 0.3, 0], [x - 1.4, 0.3, 0], color=style.NEGATIVE, stroke_width=8 * 0.6 ** k, buff=0)), run_time=0.4)
        self.wait(1)
        new = caption("Residual: output = input + correction. The identity path carries the gradient intact", style.POSITIVE)
        self.play(FadeOut(cap), FadeIn(new))
        arcs = VGroup(*[ArcBetweenPoints([x - 0.6, 1.1, 0], [x + 0.6, 1.1, 0], angle=-2.2, color=style.POSITIVE, stroke_width=4) for x in xs])
        self.play(FadeIn(arcs, lag_ratio=0.1))
        for x in reversed(xs[1:]):
            self.play(FadeIn(Arrow([x - 0.6, -0.4, 0], [x - 1.4, -0.4, 0], color=style.POSITIVE, stroke_width=8, buff=0)), run_time=0.3)
        self.wait(2.5)
