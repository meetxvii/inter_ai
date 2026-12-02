"""Explainer for diffusion. Render: ./run.sh render diffusion"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Dot, FadeIn, FadeOut, Scene, Text, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class NoiseAndBack(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Diffusion: noise, then denoise", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        rng = np.random.default_rng(1)
        a = rng.uniform(0, 2 * np.pi, 120)
        data = np.c_[np.cos(a), np.sin(a)] * 1.6
        noise = rng.normal(0, 1, (120, 2)) * 1.6
        dots = VGroup(*[Dot([*p, 0], radius=0.05, color=style.POSITIVE) for p in data])
        cap = caption("Start with data: points on a ring")
        self.play(FadeIn(dots), FadeIn(cap))
        new = caption("Forward: add a little noise at every step until only static is left", style.NEGATIVE)
        self.play(FadeOut(cap), FadeIn(new))
        cap = new
        for k in range(1, 6):
            mix = np.sqrt(1 - k / 5) * data + np.sqrt(k / 5) * noise
            self.play(*[d.animate.move_to([*p, 0]).set_color(style.NEGATIVE if k == 5 else style.POSITIVE) for d, p in zip(dots, mix)], run_time=0.5)
        new = caption("Reverse: a trained denoiser removes the noise step by step", style.POSITIVE)
        self.play(FadeOut(cap), FadeIn(new))
        fresh = rng.uniform(0, 2 * np.pi, 120)
        target = np.c_[np.cos(fresh), np.sin(fresh)] * 1.6
        for k in range(4, -1, -1):
            mix = np.sqrt(1 - k / 5) * target + np.sqrt(k / 5) * noise
            self.play(*[d.animate.move_to([*p, 0]).set_color(style.POSITIVE) for d, p in zip(dots, mix)], run_time=0.5)
        self.play(FadeOut(new), FadeIn(caption("From pure noise to a brand-new sample of the data")))
        self.wait(2.5)
