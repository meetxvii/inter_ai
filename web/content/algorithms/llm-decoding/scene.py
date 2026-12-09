"""Explainer scenes for LLM decoding. Render: ./run.sh render llm-decoding

Bars show a next-token distribution. Colour is data: blue marks the token that gets chosen.
"""

import inter_ai  # noqa: F401  (must come before manim_ml: applies the compat shim)
from inter_ai import style
from manim import DOWN, LEFT, RIGHT, UP, FadeIn, FadeOut, Rectangle, Scene, Text, VGroup, Transform


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


def title(text):
    return Text(text, font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5)


WORDS = ["the", "cat", "dog", "sat", "ate"]


def bars(probs, hot=None, keep=None):
    """Vertical bars with word labels. `keep` greys out tokens outside the allowed set; `hot` is the chosen index."""
    group = VGroup()
    for i, (w, p) in enumerate(zip(WORDS, probs)):
        allowed = keep is None or i in keep
        color = style.POSITIVE if i == hot else (style.SOFT if allowed else style.RULE)
        bar = Rectangle(width=0.9, height=max(0.04, p * 4.0), fill_color=color, fill_opacity=0.9, stroke_width=0)
        label = Text(w, font=style.FONT, color=style.FOREGROUND).scale(0.4)
        pct = Text(f"{round(p * 100)}%", font=style.FONT, color=style.MUTED).scale(0.32)
        bar.move_to([i * 1.5 - 3, bar.height / 2 - 1.5, 0])
        label.next_to(bar, DOWN, buff=0.12).set_y(-1.8)
        pct.next_to(bar, UP, buff=0.08)
        group.add(VGroup(bar, label, pct))
    return group


def softmax(z, t):
    import math

    e = [math.exp(x / t) for x in z]
    s = sum(e)
    return [x / s for x in e]


LOGITS = [2.0, 1.6, 1.2, 0.2, -0.4]


class TemperatureBars(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("Temperature"))
        t1 = bars(softmax(LOGITS, 1.0))
        cap = caption("The model's own distribution for the next word (temperature 1).")
        self.play(FadeIn(t1), FadeIn(cap))
        self.wait(4)
        t_low = bars(softmax(LOGITS, 0.4))
        self.play(Transform(t1, t_low), FadeOut(cap), FadeIn(cap := caption("Temperature 0.4 sharpens it: the top word takes almost everything.")))
        self.wait(5)
        t_high = bars(softmax(LOGITS, 3.0))
        self.play(Transform(t1, t_high), FadeOut(cap), FadeIn(cap := caption("Temperature 3 flattens it: unlikely words are chosen often.")))
        self.wait(5)
        self.play(FadeOut(cap), FadeIn(caption("As temperature approaches 0, sampling becomes greedy.")))
        self.wait(4.5)


class TopKTopP(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("Top-k and top-p"))
        probs = softmax(LOGITS, 1.0)
        base = bars(probs)
        cap = caption("Start from the model's distribution.")
        self.play(FadeIn(base), FadeIn(cap))
        self.wait(3.5)
        k2 = bars(probs, keep={0, 1})
        self.play(Transform(base, k2), FadeOut(cap), FadeIn(cap := caption("Top-k = 2 keeps the two likeliest words, however sure the model is.")))
        self.wait(5)
        p = bars(probs, keep={0, 1, 2})
        self.play(Transform(base, p), FadeOut(cap), FadeIn(cap := caption("Top-p = 0.8 keeps just enough words to cover 80% of the probability.")))
        self.wait(5)
        self.play(FadeOut(cap), FadeIn(caption("When the model is unsure the nucleus grows; when it is sure it shrinks.")))
        self.wait(4.5)


class GreedyLoops(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("Why greedy repeats"))
        line = Text("the cat .", font=style.FONT, color=style.FOREGROUND).scale(0.8).move_to([-3, 1.2, 0])
        self.play(FadeIn(line))
        cap = caption("After 'the', the most likely word is 'cat'. After 'cat', it is '.'.")
        self.play(FadeIn(cap))
        self.wait(4.5)
        full = Text("the cat . the cat . the cat . the cat .", font=style.FONT, color=style.FOREGROUND).scale(0.6).move_to([0, 0, 0])
        self.play(FadeOut(line), FadeIn(full), FadeOut(cap), FadeIn(cap := caption("After '.', 'the' is most likely again, so the same choices repeat forever.")))
        self.wait(5)
        self.play(FadeOut(cap), FadeIn(cap := caption("The text scores well on perplexity (it is predictable) and is useless to read.")))
        self.wait(5)
        self.play(FadeOut(cap), FadeIn(caption("A little randomness, or a repetition penalty, breaks the loop.")))
        self.wait(4.5)
