"""Explainer for CNNs. Render: ./run.sh render cnn"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, FadeIn, FadeOut, Rectangle, Scene, Square, Text, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class SlidingKernel(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("A kernel slides across the image", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        n, s = 8, 0.4
        img = np.zeros((n, n))
        img[:, 4:] = 1
        k = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        left = lambda r, c: [-4.2 + c * s, 1.6 - r * s, 0]
        right = lambda r, c: [1.6 + c * s, 1.2 - r * s, 0]
        inp = VGroup(*[Square(s, stroke_color=style.RULE, stroke_width=1, fill_color=style.FOREGROUND, fill_opacity=img[r, c] * 0.85).move_to(left(r, c)) for r in range(n) for c in range(n)])
        self.play(FadeIn(inp))
        cap = caption("A vertical-edge kernel: multiply the 3×3 patch under it, add the nine products")
        self.play(FadeIn(cap))
        window = Rectangle(width=3 * s, height=3 * s, color=style.NEGATIVE, stroke_width=4).move_to(left(1, 1))
        self.add(window)
        out = VGroup()
        for r in range(1, n - 1):
            for c in range(1, n - 1):
                v = float((img[r - 1 : r + 2, c - 1 : c + 2] * k).sum())
                cell = Square(s, stroke_color=style.RULE, stroke_width=1, fill_color=style.POSITIVE, fill_opacity=min(1, abs(v) / 4) * 0.9).move_to(right(r - 1, c - 1))
                out.add(cell)
                if r < 3:
                    self.play(window.animate.move_to(left(r, c)), FadeIn(cell), run_time=0.18)
                else:
                    self.add(cell)
        self.play(window.animate.move_to(left(n - 2, n - 2)), run_time=0.4)
        self.play(FadeOut(cap), FadeIn(caption("The feature map lights up exactly where brightness changes left to right", style.POSITIVE)))
        self.wait(2.5)
