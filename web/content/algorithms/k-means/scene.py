"""Explainer for k-means. Render: ./run.sh render k-means"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Dot, FadeIn, FadeOut, Scene, Star, Text, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class LloydsAlgorithm(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Assign, update, repeat", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        rng = np.random.default_rng(4)
        true_centres = np.array([[-2.6, 0.9], [0.4, 1.4], [2.4, -0.9]])
        X = np.concatenate([rng.normal(c, 0.55, (18, 2)) for c in true_centres]) + [0, -0.2]
        colors = style.CATEGORICAL[:3]
        dots = VGroup(*[Dot([*p, 0], radius=0.07, color=style.MUTED) for p in X])
        self.play(FadeIn(dots, lag_ratio=0.02), run_time=1.2)
        cap = caption("No labels. Choose k = 3 and drop three centres at random")
        self.play(FadeIn(cap))
        C = np.array([[-1.0, -1.6], [-0.4, -0.9], [0.6, -1.8]])
        stars = VGroup(*[Star(n=5, outer_radius=0.22, color=colors[j], fill_opacity=1).move_to([*C[j], 0]) for j in range(3)])
        self.play(FadeIn(stars, scale=1.5))
        self.wait(1)
        for it in range(4):
            labels = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
            if it == 0:
                new = caption("Assign: every point joins its nearest centre")
                self.play(FadeOut(cap), FadeIn(new))
                cap = new
            self.play(*[d.animate.set_color(colors[l]) for d, l in zip(dots, labels)], run_time=0.9)
            C = np.array([X[labels == j].mean(0) if np.any(labels == j) else C[j] for j in range(3)])
            if it == 0:
                new = caption("Update: every centre moves to the mean of its points")
                self.play(FadeOut(cap), FadeIn(new))
                cap = new
            self.play(*[s.animate.move_to([*C[j], 0]) for j, s in enumerate(stars)], run_time=1.1)
            if it == 1:
                new = caption("Repeat. The total squared distance can only go down")
                self.play(FadeOut(cap), FadeIn(new))
                cap = new
        new = caption("When no point changes cluster, it has converged (to a local optimum)")
        self.play(FadeOut(cap), FadeIn(new))
        self.wait(3)
