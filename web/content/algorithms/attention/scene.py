"""Explainer for attention. Render: ./run.sh render attention"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Arrow, FadeIn, FadeOut, Rectangle, Scene, Text, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class QueryKeyValue(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Attention: a soft lookup", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        words = ["the", "cat", "sat", "on", "it"]
        scores = np.array([0.2, 2.4, 0.6, 0.1, 1.0])
        weights = np.exp(scores) / np.exp(scores).sum()
        xs = [-4 + i * 2 for i in range(5)]
        labels = VGroup(*[Text(w, font=style.FONT, color=style.FOREGROUND).scale(0.5).move_to([x, 1.6, 0]) for w, x in zip(words, xs)])
        self.play(FadeIn(labels))
        cap = caption("The query (from 'it') is compared with every key: dot products give scores")
        self.play(FadeIn(cap))
        score_t = VGroup(*[Text(f"{s:.1f}", font=style.FONT, color=style.SOFT).scale(0.42).move_to([x, 0.9, 0]) for s, x in zip(scores, xs)])
        self.play(FadeIn(score_t, lag_ratio=0.15))
        new = caption("Softmax turns scores into weights that sum to 1", style.POSITIVE)
        self.play(FadeOut(cap), FadeIn(new))
        cap = new
        bars = VGroup(*[Rectangle(width=0.8, height=max(0.05, w * 3), fill_color=style.POSITIVE, fill_opacity=0.85, stroke_width=0).move_to([x, -1.0 + w * 1.5, 0]) for w, x in zip(weights, xs)])
        self.play(FadeIn(bars, lag_ratio=0.15))
        self.wait(1)
        new = caption("Output = weighted average of the values: mostly 'cat'. That's how 'it' finds its noun.")
        self.play(FadeOut(cap), FadeIn(new))
        self.play(*[FadeIn(Arrow([x, -1.2, 0], [0, -2.0, 0], color=style.POSITIVE, stroke_width=1 + 8 * w, buff=0.05)) for w, x in zip(weights, xs)])
        self.wait(2.5)
