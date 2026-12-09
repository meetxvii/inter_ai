"""Explainer scenes for LLM inference. Render: ./run.sh render llm-inference

A row of squares is the context. Filled = computed this pass, grey = read from the cache.
"""

import inter_ai  # noqa: F401  (must come before manim_ml: applies the compat shim)
from inter_ai import style
from manim import DOWN, LEFT, UP, FadeIn, FadeOut, Rectangle, Scene, Text, VGroup, Transform


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


def title(text):
    return Text(text, font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5)


def row(n, fresh_from, total=12, y=0.6):
    """`total` squares; the first `n` exist; those at index >= fresh_from are computed this pass."""
    cells = VGroup()
    for i in range(total):
        if i >= n:
            cell = Rectangle(width=0.7, height=0.7, stroke_color=style.RULE, stroke_width=2, fill_opacity=0)
        elif i >= fresh_from:
            cell = Rectangle(width=0.7, height=0.7, stroke_color=style.FOREGROUND, stroke_width=2, fill_color=style.FOREGROUND, fill_opacity=0.95)
        else:
            cell = Rectangle(width=0.7, height=0.7, stroke_color=style.MUTED, stroke_width=2, fill_color=style.RULE, fill_opacity=1)
        cells.add(cell)
    cells.arrange(buff=0.12).move_to([0, y, 0])
    return cells


class NoCache(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("Without a cache"))
        shown = row(5, 0)
        cap = caption("Pass 1: the prompt of 5 tokens is read. All 5 positions are computed.")
        self.play(FadeIn(shown), FadeIn(cap))
        self.wait(4)
        for n, note in [(6, "Pass 2: one new token, but all 6 positions are recomputed."), (7, "Pass 3: 7 positions. The old ones cannot have changed, yet they are recomputed."), (8, "Pass 4: 8 positions. Work per token grows with the context.")]:
            new = row(n, 0)
            self.play(Transform(shown, new), FadeOut(cap), FadeIn(cap := caption(note)))
            self.wait(4)
        self.play(FadeOut(cap), FadeIn(caption("Total work grows with the square of the output length.")))
        self.wait(4)


class WithCache(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("With a KV cache"))
        shown = row(5, 0)
        cap = caption("Prefill: the prompt is read once and its keys and values are stored.")
        self.play(FadeIn(shown), FadeIn(cap))
        self.wait(4)
        for n, note in [(6, "Pass 2: only the new token is computed. The other five are read from the cache."), (7, "Pass 3: again one new position. Grey squares cost memory reads, not computation."), (8, "Pass 4: one position per token, however long the context.")]:
            new = row(n, n - 1)
            self.play(Transform(shown, new), FadeOut(cap), FadeIn(cap := caption(note)))
            self.wait(4)
        self.play(FadeOut(cap), FadeIn(caption("Work per token is now linear in context. The price is the memory the cache occupies.")))
        self.wait(4)


class MemoryGrows(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("The cache is the limit"))
        bar_bg = Rectangle(width=9, height=0.7, stroke_color=style.MUTED, stroke_width=2).move_to([0, 0.6, 0])
        self.play(FadeIn(bar_bg))
        cap = caption("A GPU has a fixed amount of memory for the cache.")
        self.play(FadeIn(cap))
        self.wait(3.5)
        used = Rectangle(width=2.2, height=0.7, stroke_width=0, fill_color=style.FOREGROUND, fill_opacity=0.9).move_to(bar_bg.get_left() + [1.1, 0, 0])
        self.play(FadeIn(used), FadeOut(cap), FadeIn(cap := caption("One long request, at 0.5 MiB per token for a 7B model, takes a large slice.")))
        self.wait(4.5)
        more = Rectangle(width=8.9, height=0.62, stroke_width=0, fill_color=style.FOREGROUND, fill_opacity=0.9).move_to(bar_bg.get_left() + [4.45 + 0.05, 0, 0])
        self.play(Transform(used, more), FadeOut(cap), FadeIn(cap := caption("A few requests, or a longer context, fill it. New requests must wait.")))
        self.wait(4.5)
        self.play(FadeOut(cap), FadeIn(cap := caption("So: share keys across heads (GQA), store smaller values (int8), share prompts across requests.")))
        self.wait(5)
        self.play(FadeOut(cap), FadeIn(caption("Each lever cuts bytes, not computation. That is why serving is a memory problem.")))
        self.wait(4)
