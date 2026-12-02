"""Explainer for gradient boosting. Render: ./run.sh render gradient-boosting"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Axes, Create, Dot, FadeIn, FadeOut, Line, Scene, Text, Transform, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


def best_stump(x, r):
    best = None
    for t in (x[1:] + x[:-1]) / 2:
        left, right = r[x <= t].mean(), r[x > t].mean()
        sse = ((r - np.where(x <= t, left, right)) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, t, left, right)
    return best[1:]


class FitResiduals(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Fit the residuals, add a little, repeat", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        axes = Axes(x_range=[-1.1, 1.1], y_range=[-1.3, 1.3], x_length=9, y_length=4.4, axis_config={"color": style.RULE, "include_tip": False}).shift(UP * 0.1)
        rng = np.random.default_rng(1)
        x = np.sort(rng.uniform(-1, 1, 30))
        y = np.sin(3 * x) * 0.9 + rng.normal(0, 0.08, 30)
        dots = VGroup(*[Dot(axes.c2p(a, b), radius=0.06, color=style.FOREGROUND) for a, b in zip(x, y)])
        self.play(Create(axes), FadeIn(dots), run_time=1.2)

        F = np.full_like(x, y.mean())
        stumps = []
        lr = 0.5

        def curve():
            def f(v):
                out = y.mean()
                for t, a, b in stumps:
                    out += lr * (a if v <= t else b)
                return out

            return axes.plot(f, x_range=[-1.05, 1.05], color=style.POSITIVE, stroke_width=4, use_smoothing=False, discontinuities=[s[0] for s in stumps], dt=0.001)

        def residual_lines():
            return VGroup(*[Line(axes.c2p(a, b), axes.c2p(a, f), color=style.NEGATIVE, stroke_width=2.5) for a, b, f in zip(x, y, F)])

        model = curve()
        res = residual_lines()
        cap = caption("Start with the simplest guess: the average")
        self.play(Create(model), FadeIn(cap))
        self.wait(1)
        new = caption("Orange: what the model still gets wrong (the residuals)", style.NEGATIVE)
        self.play(Create(res), FadeOut(cap), FadeIn(new))
        cap = new
        self.wait(1)
        for m in range(6):
            t, a, b = best_stump(x, y - F)
            if m == 0:
                new = caption("Fit one tiny tree (a single split) to the residuals, add half of it")
                self.play(FadeOut(cap), FadeIn(new))
                cap = new
            stumps.append((t, a, b))
            F = F + lr * np.where(x <= t, a, b)
            self.play(Transform(model, curve()), Transform(res, residual_lines()), run_time=0.9 if m else 1.5)
            if m == 1:
                new = caption("Recompute the residuals and fit the next tree to those")
                self.play(FadeOut(cap), FadeIn(new))
                cap = new
        new = caption("Each tree is weak; together they follow the curve. Smaller steps generalise better.")
        self.play(FadeOut(cap), FadeIn(new))
        self.wait(3)
