"""Explainer for SVMs. Render: ./run.sh render svm"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Circle, Create, DashedLine, Dot, FadeIn, FadeOut, Line, Polygon, Scene, Text, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class MaxMargin(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("The widest street", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        rng = np.random.default_rng(3)
        # Street geometry: middle line through c along d, kerbs at ±h along the normal n.
        c = np.array([0.1, -0.3])
        d = np.array([1, -1]) / np.sqrt(2)
        n = np.array([1, 1]) / np.sqrt(2)
        h = 0.6
        dist = lambda p: (p - c) @ n
        blue = [p for p in rng.normal([1.6, 0.6], 0.5, (40, 2)) if dist(p) > h + 0.2][:12]
        orange = [p for p in rng.normal([-1.5, -1.1], 0.5, (40, 2)) if dist(p) < -h - 0.2][:12]
        # Support vectors placed exactly on the kerbs.
        sv_blue = np.array([c - 0.7 * d + h * n, c + 0.9 * d + h * n])
        sv_orange = np.array([c + 0.2 * d - h * n, c - 1.3 * d - h * n])
        dots = VGroup(*[Dot([*p, 0], radius=0.07, color=style.POSITIVE) for p in np.r_[blue, sv_blue]])
        dots.add(*[Dot([*p, 0], radius=0.07, color=style.NEGATIVE) for p in np.r_[orange, sv_orange]])
        dots.set_z_index(2)  # keep points above the street fill
        self.play(FadeIn(dots, lag_ratio=0.03), run_time=1.2)

        cap = caption("Many lines separate the classes. Which one should we trust?")
        self.play(FadeIn(cap))
        candidates = VGroup(
            Line([-2.2, 2.2, 0], [1.8, -2.6, 0], color=style.MUTED),
            Line([-3.4, 1.0, 0], [3.4, -1.6, 0], color=style.MUTED),
            Line([-1.0, 2.4, 0], [1.0, -2.8, 0], color=style.MUTED),
        )
        self.play(Create(candidates, lag_ratio=0.3), run_time=2)
        self.wait(1)

        c3, d3, n3 = (np.array([*v, 0]) for v in (c, d, n))
        L = 3.0  # half-length of the street, short enough to stay clear of the title
        street = Polygon(c3 - L * d3 - h * n3, c3 + L * d3 - h * n3, c3 + L * d3 + h * n3, c3 - L * d3 + h * n3, stroke_width=0, fill_color=style.RULE, fill_opacity=0.6)
        mid = Line(c3 - L * d3, c3 + L * d3, color=style.FOREGROUND, stroke_width=4)
        kerbs = VGroup(DashedLine(c3 - L * d3 + h * n3, c3 + L * d3 + h * n3, color=style.FOREGROUND), DashedLine(c3 - L * d3 - h * n3, c3 + L * d3 - h * n3, color=style.FOREGROUND))
        new = caption("The SVM picks the line with the widest empty street around it")
        self.play(FadeOut(candidates), FadeOut(cap), FadeIn(new))
        cap = new
        self.play(FadeIn(street), Create(mid), Create(kerbs), run_time=1.8)
        self.wait(1)
        rings = VGroup(*[Circle(radius=0.17, color=style.FOREGROUND, stroke_width=3).move_to([*p, 0]) for p in np.r_[sv_blue, sv_orange]])
        new = caption("Only the points on the kerbs hold it in place: the support vectors")
        self.play(Create(rings), FadeOut(cap), FadeIn(new))
        cap = new
        self.wait(2)
        new = caption("Move any other point and nothing changes. A soft margin lets a few points into the road.")
        self.play(FadeOut(cap), FadeIn(new))
        self.wait(3)
