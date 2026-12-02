"""Explainer for autoencoders. Render: ./run.sh render autoencoder-vae"""

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, FadeIn, FadeOut, Polygon, Rectangle, Scene, Text, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class Bottleneck(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Squeeze, then rebuild", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        enc = Polygon([-4.5, 1.6, 0], [-1.0, 0.4, 0], [-1.0, -0.4, 0], [-4.5, -1.6, 0], color=style.POSITIVE, fill_opacity=0.15)
        dec = Polygon([1.0, 0.4, 0], [4.5, 1.6, 0], [4.5, -1.6, 0], [1.0, -0.4, 0], color=style.POSITIVE, fill_opacity=0.15)
        code = Rectangle(width=1.6, height=0.8, color=style.NEGATIVE, stroke_width=4)
        labels = VGroup(Text("encoder", font=style.FONT, color=style.FOREGROUND).scale(0.4).move_to([-2.9, 0, 0]), Text("code", font=style.FONT, color=style.NEGATIVE).scale(0.4), Text("decoder", font=style.FONT, color=style.FOREGROUND).scale(0.4).move_to([2.9, 0, 0]))
        cap = caption("The encoder squeezes the input into a few numbers; the decoder rebuilds it")
        self.play(FadeIn(enc), FadeIn(dec), FadeIn(code), FadeIn(labels), FadeIn(cap))
        self.wait(1.5)
        new = caption("Too small to copy everything, so it has to learn the data's structure")
        self.play(FadeOut(cap), FadeIn(new))
        cap = new
        self.wait(1.5)
        new = caption("VAE: codes are kept near a bell curve, so any random code decodes to something sensible", style.POSITIVE)
        self.play(FadeOut(cap), FadeIn(new))
        self.wait(2.5)
