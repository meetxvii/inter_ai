"""Explainer for PCA. Render: ./run.sh render pca"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Create, Dot, FadeIn, FadeOut, Line, Scene, Text, ValueTracker, VGroup, always_redraw


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class MaxVariance(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("The direction of greatest spread", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        rng = np.random.default_rng(2)
        a = 0.55
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        X = (rng.normal(0, 1, (40, 2)) * [1.4, 0.4]) @ R.T + [0.4, -0.4]
        mean = X.mean(0)
        dots = VGroup(*[Dot([*p, 0], radius=0.06, color=style.FOREGROUND) for p in X])
        self.play(FadeIn(dots, lag_ratio=0.02))

        theta = ValueTracker(2.2)

        def direction():
            return np.array([np.cos(theta.get_value()), np.sin(theta.get_value())])

        line = always_redraw(lambda: Line([*(mean - 3.0 * direction()), 0], [*(mean + 3.0 * direction()), 0], color=style.POSITIVE, stroke_width=3))
        shadows = always_redraw(
            lambda: VGroup(*[Dot([*(mean + ((p - mean) @ direction()) * direction()), 0], radius=0.05, color=style.POSITIVE) for p in X])
        )
        drops = always_redraw(
            lambda: VGroup(*[Line([*p, 0], [*(mean + ((p - mean) @ direction()) * direction()), 0], color=style.NEGATIVE, stroke_width=1.5) for p in X])
        )
        readout = always_redraw(
            lambda: Text(f"spread of the shadows: {np.var((X - mean) @ direction()):.2f}", font=style.FONT, color=style.POSITIVE)
            .scale(0.4)
            .to_corner(UP + LEFT, buff=0.5)
            .shift(DOWN * 0.6)
        )
        cap = caption("Project every point onto a line through the middle")
        self.play(Create(line), FadeIn(cap))
        self.play(FadeIn(drops), FadeIn(shadows), FadeIn(readout))
        self.wait(1)
        new = caption("Turn the line: the shadows spread out more at some angles than others")
        self.play(FadeOut(cap), FadeIn(new))
        cap = new
        self.play(theta.animate.set_value(3.2), run_time=2.5)
        self.play(theta.animate.set_value(a), run_time=2.5)
        new = caption("Widest spread = smallest orange errors. That direction is PC1", style.POSITIVE)
        self.play(FadeOut(cap), FadeIn(new))
        cap = new
        self.wait(1.5)
        pc2 = Line([*(mean - 1.6 * np.array([-np.sin(a), np.cos(a)])), 0], [*(mean + 1.6 * np.array([-np.sin(a), np.cos(a)])), 0], color=style.MUTED, stroke_width=3)
        new = caption("PC2 is the best direction at right angles to it. Keep the first few, drop the rest")
        self.play(Create(pc2), FadeOut(cap), FadeIn(new))
        self.wait(3)
