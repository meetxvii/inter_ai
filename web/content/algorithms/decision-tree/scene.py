"""Explainer for decision trees. Render: ./run.sh render decision-tree"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, RIGHT, UP, Create, Dot, FadeIn, FadeOut, Line, Rectangle, Scene, Text, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


def node(label, color=style.FOREGROUND):
    t = Text(label, font=style.FONT, color=color).scale(0.34)
    box = Rectangle(width=t.width + 0.3, height=0.45, color=style.MUTED, stroke_width=2).move_to(t)
    return VGroup(box, t)


class Splitting(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Greedy splitting", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        # data: class 1 in the top-right quadrant region, class 0 elsewhere
        rng = np.random.default_rng(2)
        pts = rng.uniform(-1, 1, (60, 2))
        labels = ((pts[:, 0] > -0.1) & (pts[:, 1] > 0.15)).astype(int)
        origin = np.array([-3.2, -0.2, 0])
        scale = 1.8
        to3 = lambda p: origin + np.array([p[0] * scale, p[1] * scale, 0])
        frame = Rectangle(width=2 * scale, height=2 * scale, color=style.RULE).move_to(origin)
        dots = VGroup(*[Dot(to3(p), radius=0.06, color=style.POSITIVE if l else style.NEGATIVE) for p, l in zip(pts, labels)])
        self.play(Create(frame), FadeIn(dots, lag_ratio=0.02), run_time=1.5)
        cap = caption("Try every feature and threshold; keep the cut that makes both sides purest")
        self.play(FadeIn(cap))

        cut1 = Line(to3([-0.1, -1]), to3([-0.1, 1]), color=style.FOREGROUND, stroke_width=4)
        root = node("x ≤ −0.10 ?").move_to([2.6, 2.0, 0])
        self.play(Create(cut1), FadeIn(root), run_time=1.5)
        leaf_l = node("orange (pure)", style.NEGATIVE).move_to([1.2, 0.8, 0])
        mid = node("y ≤ 0.15 ?").move_to([4.0, 0.8, 0])
        self.play(
            Create(Line(root.get_bottom(), leaf_l.get_top(), color=style.MUTED)),
            Create(Line(root.get_bottom(), mid.get_top(), color=style.MUTED)),
            FadeIn(leaf_l),
            FadeIn(mid),
        )
        self.wait(1.5)
        new = caption("The right side is still mixed, so split it again")
        self.play(FadeOut(cap), FadeIn(new))
        cap = new
        cut2 = Line(to3([-0.1, 0.15]), to3([1, 0.15]), color=style.FOREGROUND, stroke_width=4)
        leaf_a = node("orange", style.NEGATIVE).move_to([3.2, -0.4, 0])
        leaf_b = node("blue", style.POSITIVE).move_to([4.9, -0.4, 0])
        self.play(Create(cut2), run_time=1.2)
        self.play(
            Create(Line(mid.get_bottom(), leaf_a.get_top(), color=style.MUTED)),
            Create(Line(mid.get_bottom(), leaf_b.get_top(), color=style.MUTED)),
            FadeIn(leaf_a),
            FadeIn(leaf_b),
        )
        self.wait(1.5)
        new = caption("Every leaf is a rectangle on the plane, and its majority class is the prediction")
        self.play(FadeOut(cap), FadeIn(new))
        cap = new
        self.wait(2)
        new = caption("Keep splitting and you'll fit every noisy point: limit depth or prune")
        self.play(FadeOut(cap), FadeIn(new))
        self.wait(3)
