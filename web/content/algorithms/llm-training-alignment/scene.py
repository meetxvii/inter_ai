"""Explainer scenes for training and alignment. Render: ./run.sh render llm-training-alignment

Colour is data: blue marks the preferred reply, orange the rejected one.
"""

import inter_ai  # noqa: F401  (must come before manim_ml: applies the compat shim)
from inter_ai import style
from manim import DOWN, LEFT, RIGHT, UP, Arrow, FadeIn, FadeOut, Rectangle, RoundedRectangle, Scene, Text, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


def title(text):
    return Text(text, font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5)


def box(label, pos, color=style.SOFT, w=3.0, h=0.9, scale=0.4):
    rect = RoundedRectangle(corner_radius=0.12, width=w, height=h, color=color, stroke_width=3)
    text = Text(label, font=style.FONT, color=style.FOREGROUND).scale(scale)
    g = VGroup(rect, text)
    g.move_to(pos)
    return g


class TrainingPipeline(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("Three stages"))
        a = box("1. Pretrain", [-4.4, 0.7, 0], w=2.6)
        b = box("2. SFT", [0, 0.7, 0], w=2.6)
        c = box("3. Preference tuning", [4.4, 0.7, 0], w=3.2)
        arrows = [Arrow(a.get_right(), b.get_left(), buff=0.1, color=style.SOFT, stroke_width=3), Arrow(b.get_right(), c.get_left(), buff=0.1, color=style.SOFT, stroke_width=3)]
        self.play(FadeIn(a))
        cap = caption("Pretraining: predict the next token on web text. The model learns language, and the web's mess.")
        self.play(FadeIn(cap))
        self.wait(5)
        self.play(FadeIn(arrows[0]), FadeIn(b), FadeOut(cap), FadeIn(cap := caption("SFT: imitate curated, helpful demonstrations. The format and tone of an assistant.")))
        self.wait(5)
        self.play(FadeIn(arrows[1]), FadeIn(c), FadeOut(cap), FadeIn(cap := caption("Preference tuning: people compare two replies, and the model moves toward the preferred one.")))
        self.wait(5)
        self.play(FadeOut(cap), FadeIn(caption("Each stage uses a different signal: raw text, ideal examples, then comparisons.")))
        self.wait(4.5)


class PreferencePair(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("A preference pair and the leash"))
        good = box("Clear, correct answer", [-3.4, 1.0, 0], style.POSITIVE, w=4.4)
        bad = box("Confident wrong answer", [3.4, 1.0, 0], style.NEGATIVE, w=4.4)
        self.play(FadeIn(good), FadeIn(bad))
        cap = caption("Chosen (blue) and rejected (orange). Raise one relative to the other.")
        self.play(FadeIn(cap))
        self.wait(5)
        ref = Text("log-ratio = log( new model / SFT model )", font=style.FONT, color=style.FOREGROUND).scale(0.5).move_to([0, -0.4, 0])
        self.play(FadeIn(ref), FadeOut(cap), FadeIn(cap := caption("DPO compares log-ratios against the frozen SFT model, not raw probabilities.")))
        self.wait(5.5)
        beta = Text("beta controls the leash", font=style.FONT, color=style.FOREGROUND).scale(0.55).move_to([0, -1.3, 0])
        self.play(FadeIn(beta), FadeOut(cap), FadeIn(cap := caption("Large beta: stay near the SFT model. Small beta: chase reward and risk collapsing to one reply.")))
        self.wait(6)
        self.play(FadeOut(cap), FadeIn(caption("The optimum is the SFT model reweighted by exp(reward / beta). DPO and RLHF share it.")))
        self.wait(5)


class LowRankUpdate(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("LoRA"))
        big = Rectangle(width=3.2, height=3.2, stroke_color=style.FOREGROUND, stroke_width=3).move_to([-4, 0.3, 0])
        big_label = Text("full update\nd x d numbers", font=style.FONT, color=style.FOREGROUND).scale(0.4).move_to(big)
        self.play(FadeIn(big), FadeIn(big_label))
        cap = caption("Fine-tuning a layer normally learns a full d x d update: millions of numbers.")
        self.play(FadeIn(cap))
        self.wait(5)
        b = Rectangle(width=0.7, height=3.2, stroke_color=style.FOREGROUND, stroke_width=3).move_to([1.2, 0.3, 0])
        a = Rectangle(width=3.2, height=0.7, stroke_color=style.FOREGROUND, stroke_width=3).move_to([3.7, 0.3, 0])
        times = Text("x", font=style.FONT, color=style.FOREGROUND).scale(0.6).move_to([2.2, 0.3, 0])
        eq = Text("=", font=style.FONT, color=style.FOREGROUND).scale(0.8).move_to([-1.9, 0.3, 0])
        self.play(FadeIn(b), FadeIn(a), FadeIn(times), FadeIn(eq), FadeOut(cap), FadeIn(cap := caption("LoRA learns two thin matrices instead: d x r and r x d, with r around 8.")))
        self.wait(5.5)
        self.play(FadeOut(cap), FadeIn(cap := caption("2dr numbers instead of d squared. For d = 4096 and r = 8: 65,536 instead of 16.8 million.")))
        self.wait(5.5)
        self.play(FadeOut(cap), FadeIn(caption("The base weights stay frozen, so you can keep one small adapter per task.")))
        self.wait(4.5)
