"""Explainer for embeddings. Render: ./run.sh render embeddings"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, FadeIn, FadeOut, Scene, Text, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class ContextPull(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Words that share contexts move together", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        groups = [(["cat", "dog", "cow"], style.CATEGORICAL[2], [-4, 0.9]), (["red", "blue", "green"], style.CATEGORICAL[3], [3.6, 1.0]), (["one", "two", "three"], style.CATEGORICAL[4], [0, -1.4])]
        rng = np.random.default_rng(3)
        words = VGroup()
        targets = []
        offsets = [(-0.9, 0.35), (0.9, 0.25), (0.0, -0.45)]  # fixed spots within a cluster so labels never overlap
        for names, color, centre in groups:
            for name, (dx, dy) in zip(names, offsets):
                words.add(Text(name, font=style.FONT, color=color).scale(0.5).move_to([rng.uniform(-5, 5), rng.uniform(-2.2, 2.2), 0]))
                targets.append([centre[0] + dx, centre[1] + dy, 0])
        cap = caption("Start: every word is a random point")
        self.play(FadeIn(words), FadeIn(cap))
        self.wait(1)
        new = caption("'the cat eats', 'the dog eats': shared neighbours pull vectors together")
        self.play(FadeOut(cap), FadeIn(new))
        self.play(*[w.animate.move_to(t) for w, t in zip(words, targets)], run_time=3)
        self.play(FadeOut(new), FadeIn(caption("Nobody labelled the topics: the geometry comes from co-occurrence alone")))
        self.wait(2.5)
