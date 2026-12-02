"""Explainer for the perceptron. Render: ./run.sh render perceptron"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Circle, Create, Dot, FadeIn, FadeOut, Line, Scene, Text, Transform, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


def boundary(w):
    d = np.array([-w[1], w[0]]) / np.hypot(w[0], w[1])
    p0 = -w[2] * np.array(w[:2]) / (w[0] ** 2 + w[1] ** 2)
    return Line([*(p0 - 4 * d), 0], [*(p0 + 4 * d), 0], color=style.FOREGROUND, stroke_width=4)


class PerceptronRule(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Learning from mistakes", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        rng = np.random.default_rng(2)
        X = np.r_[rng.normal([1.6, 0.9], 0.45, (10, 2)), rng.normal([-1.6, -0.9], 0.45, (10, 2))]
        y = np.r_[np.ones(10), -np.ones(10)]
        self.play(FadeIn(VGroup(*[Dot([*p, 0], radius=0.08, color=style.POSITIVE if t > 0 else style.NEGATIVE) for p, t in zip(X, y)])))
        w = np.array([0.2, -1.0, 0.3])
        line = boundary(w)
        cap = caption("A random line: some points are on the wrong side")
        self.play(Create(line), FadeIn(cap))
        for k in range(4):
            wrong = [i for i in range(20) if y[i] * (X[i] @ w[:2] + w[2]) <= 0]
            if not wrong:
                break
            i = wrong[0]
            ring = Circle(radius=0.2, color=style.NEGATIVE, stroke_width=4).move_to([*X[i], 0])
            if k == 0:
                new = caption("Each mistake nudges the weights toward the misclassified point", style.NEGATIVE)
                self.play(FadeOut(cap), FadeIn(new))
                cap = new
            self.play(Create(ring), run_time=0.5)
            w = w + 0.5 * y[i] * np.array([*X[i], 1])
            self.play(Transform(line, boundary(w)), FadeOut(ring), run_time=1)
        new = caption("Separable data: it stops once nothing is wrong. XOR: it never stops.")
        self.play(FadeOut(cap), FadeIn(new))
        self.wait(2.5)
