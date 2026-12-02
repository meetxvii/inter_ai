"""Explainer for the Transformer. Render: ./run.sh render transformer"""

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Arrow, FadeIn, FadeOut, RoundedRectangle, Scene, Text, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


def box(label, y, color=style.MUTED):
    t = Text(label, font=style.FONT, color=style.FOREGROUND).scale(0.4)
    return VGroup(RoundedRectangle(corner_radius=0.12, width=4.6, height=0.6, color=color, stroke_width=2.5).move_to([0, y, 0]), t.move_to([0, y, 0]))


class BlockDiagram(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Inside a Transformer block", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        steps = [
            ("token embedding + position", -2.2, style.MUTED, "Words become vectors, plus a signal saying where each one sits"),
            ("multi-head self-attention", -1.0, style.POSITIVE, "Attention: every token gathers information from the others"),
            ("add & layer norm", 0.0, style.MUTED, "Add the input back (residual) and normalise"),
            ("feed-forward network", 1.0, style.POSITIVE, "A small MLP transforms each token on its own"),
            ("add & layer norm", 2.0, style.MUTED, "Residual again. Stack this block dozens of times."),
        ]
        prev, cap = None, None
        for label, y, color, text in steps:
            b = box(label, y, color)
            anims = [FadeIn(b)]
            if prev is not None:
                anims.append(FadeIn(Arrow([0, prev + 0.3, 0], [0, y - 0.3, 0], color=style.RULE, buff=0.02)))
            new = caption(text, color if color != style.MUTED else style.SOFT)
            anims += [FadeIn(new)] + ([FadeOut(cap)] if cap else [])
            self.play(*anims, run_time=1)
            cap = new
            prev = y
            self.wait(1)
        self.wait(2)
