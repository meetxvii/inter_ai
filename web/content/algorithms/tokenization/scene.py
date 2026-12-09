"""Explainer scenes for tokenization (BPE). Render: ./run.sh render tokenization

Colour is data; these scenes use only neutral ink, with the forward blue for the one pair being merged.
"""

import inter_ai  # noqa: F401  (must come before manim_ml: applies the compat shim)
from inter_ai import style
from manim import DOWN, LEFT, UP, FadeIn, FadeOut, RoundedRectangle, Scene, Text, VGroup, Write


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


def title(text):
    return Text(text, font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5)


def chips(tokens, y, hot=(), size=0.5):
    group = VGroup()
    for t in tokens:
        color = style.POSITIVE if t in hot else style.SOFT
        label = Text(t, font=style.FONT, color=style.FOREGROUND).scale(size)
        box = RoundedRectangle(corner_radius=0.08, width=max(0.6, label.width + 0.3), height=0.7, color=color, stroke_width=3)
        label.move_to(box)
        group.add(VGroup(box, label))
    group.arrange(buff=0.08).move_to([0, y, 0])
    return group


class MergeLoop(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("The merge loop"))
        rows = [
            (["n", "e", "w", "e", "s", "t", "·"], ()),
            (["n", "e", "w", "e", "s", "t", "·"], ("e", "s")),
            (["n", "e", "w", "es", "t", "·"], ("es", "t")),
            (["n", "e", "w", "est", "·"], ()),
        ]
        notes = [
            "Start from single characters. A · marks the end of a word.",
            "Count adjacent pairs across the whole corpus. 'e s' is the most frequent.",
            "Merge it into one token everywhere. Count again: now 'es t' wins.",
            "Repeat until the vocabulary is the size you want. The merge list is the tokenizer.",
        ]
        shown = None
        cap = None
        for (tokens, hot), note in zip(rows, notes):
            new = chips(tokens, 0.4, hot)
            newcap = caption(note, style.POSITIVE if hot else style.SOFT)
            if shown is None:
                self.play(FadeIn(new), FadeIn(newcap))
            else:
                self.play(FadeOut(shown), FadeIn(new), FadeOut(cap), FadeIn(newcap))
            shown, cap = new, newcap
            self.wait(4.5)


class RareAndNumbers(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("Rare words and numbers"))
        common = chips(["the", "·"], 1.4)
        rare = chips(["zy", "go", "t", "ic", "·"], 0.1)
        number = chips(["20", "2", "6", "·"], -1.2)
        cap = caption("A frequent word is one token.")
        self.play(FadeIn(common), FadeIn(cap))
        self.wait(3.5)
        self.play(FadeIn(rare), FadeOut(cap), FadeIn(cap := caption("A rare word splits into pieces the model has seen: 4 tokens for 1 word.")))
        self.wait(4.5)
        self.play(FadeIn(number), FadeOut(cap), FadeIn(cap := caption("Numbers split by frequency, not place value, so '2026' and '2027' can look different.")))
        self.wait(5)
        self.play(FadeOut(cap), FadeIn(caption("More pieces per word means higher cost and less text in the context window.")))
        self.wait(4.5)


class VocabCost(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("Vocabulary size is a trade"))
        small = Text("Small vocabulary", font=style.FONT, color=style.FOREGROUND).scale(0.5).move_to([-3.2, 1.6, 0])
        big = Text("Large vocabulary", font=style.FONT, color=style.FOREGROUND).scale(0.5).move_to([3.2, 1.6, 0])
        small_seq = chips(["t", "h", "e", "·", "c", "a", "t", "·"], 0.5, size=0.35).scale(0.75).move_to([-3.2, 0.5, 0])
        big_seq = chips(["the·", "cat·"], 0.5, size=0.4).move_to([3.2, 0.5, 0])
        self.play(FadeIn(small), FadeIn(big))
        self.play(FadeIn(small_seq), FadeIn(big_seq))
        cap = caption("Large vocabulary: short sequences, so cheaper attention and a smaller KV cache.")
        self.play(FadeIn(cap))
        self.wait(5)
        a = Text("Small table\nlong sequences", font=style.FONT, color=style.SOFT).scale(0.4).move_to([-3.2, -1.1, 0])
        b = Text("Big embedding + output matrices\nrare tokens barely trained", font=style.FONT, color=style.SOFT).scale(0.4).move_to([3.2, -1.1, 0])
        self.play(Write(a), Write(b), FadeOut(cap), FadeIn(cap := caption("But every extra token is another row to store and learn.")))
        self.wait(5)
        self.play(FadeOut(cap), FadeIn(caption("Real models pick tens of thousands to a few hundred thousand tokens.")))
        self.wait(4.5)
