"""Explainer for policy gradients. Render: ./run.sh render policy-gradient"""

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, FadeIn, FadeOut, Rectangle, Scene, Text, Transform, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


def bars(probs, highlight=None):
    g = VGroup()
    for i, (name, p) in enumerate(zip(["up", "right", "down", "left"], probs)):
        color = style.POSITIVE if i == highlight else style.MUTED
        g.add(Rectangle(width=1.0, height=max(0.05, p * 4), fill_color=color, fill_opacity=0.9, stroke_width=0).move_to([-2.4 + i * 1.6, -1.6 + p * 2, 0]))
        g.add(Text(name, font=style.FONT, color=style.SOFT).scale(0.35).move_to([-2.4 + i * 1.6, -2.0, 0]))
    return g


class ReinforceGood(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Reinforce what worked", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        b = bars([0.25, 0.25, 0.25, 0.25])
        cap = caption("The policy: a probability for each move in this square")
        self.play(FadeIn(b), FadeIn(cap))
        self.wait(1)
        new = caption("An episode that went 'right' here ended well: make 'right' more likely", style.POSITIVE)
        self.play(FadeOut(cap), FadeIn(new), Transform(b, bars([0.18, 0.46, 0.18, 0.18], 1)), run_time=1.5)
        cap = new
        self.wait(1)
        new = caption("An episode that went 'down' ended badly: make 'down' less likely", style.NEGATIVE)
        self.play(FadeOut(cap), FadeIn(new), Transform(b, bars([0.2, 0.55, 0.05, 0.2], 1)), run_time=1.5)
        cap = new
        self.wait(1)
        self.play(FadeOut(cap), FadeIn(caption("Compare each return to the usual (a baseline) and learning gets much steadier")))
        self.wait(2.5)
