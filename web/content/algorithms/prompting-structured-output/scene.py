"""Explainer scenes for prompting and structured output. Render: ./run.sh render prompting-structured-output

Colour is data: blue marks the model's reply, orange a failed check.
"""

import inter_ai  # noqa: F401  (must come before manim_ml: applies the compat shim)
from inter_ai import style
from manim import DOWN, LEFT, UP, Arrow, FadeIn, FadeOut, RoundedRectangle, Scene, Text, VGroup, Write


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


def title(text):
    return Text(text, font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5)


def box(label, pos, color=style.SOFT, w=3.4, h=0.9, scale=0.4):
    rect = RoundedRectangle(corner_radius=0.12, width=w, height=h, color=color, stroke_width=3)
    text = Text(label, font=style.FONT, color=style.FOREGROUND).scale(scale)
    g = VGroup(rect, text)
    g.move_to(pos)
    return g


class ValidateRetryLoop(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("Validate, then retry"))
        reply = box('{"age": "34"}', [-4.2, 0.9, 0], style.POSITIVE)
        check = box("Schema check", [0, 0.9, 0], w=2.8)
        bad = box("x  age: expected integer", [3.6, 0.9, 0], style.NEGATIVE, w=4.0, scale=0.36)
        self.play(FadeIn(reply))
        cap = caption("The model replies. The text parses as JSON, but is it right?")
        self.play(FadeIn(cap))
        self.wait(4.5)
        a1 = Arrow(reply.get_right(), check.get_left(), buff=0.1, color=style.SOFT, stroke_width=3)
        self.play(FadeIn(check), FadeIn(a1), FadeOut(cap), FadeIn(cap := caption("The schema check compares it with the rules: types, allowed values, required fields.")))
        self.wait(5)
        a2 = Arrow(check.get_right(), bad.get_left(), buff=0.1, color=style.NEGATIVE, stroke_width=3)
        self.play(FadeIn(bad), FadeIn(a2), FadeOut(cap), FadeIn(cap := caption("It finds an error: age is a string. A precise message says exactly what to fix.", style.NEGATIVE)))
        self.wait(5.5)
        fix = box('{"age": 34}', [-4.2, -1.0, 0], style.POSITIVE)
        self.play(FadeIn(fix), FadeOut(cap), FadeIn(cap := caption("The error goes back to the model. The retry fixes it.")))
        self.wait(5)
        self.play(FadeOut(cap), FadeIn(caption("Cap the retries. Past the cap, return an error to the caller instead of bad data.")))
        self.wait(5)


class FewShotExamples(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("Few-shot examples"))
        instr = box("Instructions + schema", [0, 1.8, 0], w=5.4)
        ex1 = box("Example 1: input -> JSON", [0, 0.6, 0], w=5.4)
        ex2 = box("Example 2: input -> JSON", [0, -0.6, 0], w=5.4)
        new = box("Your real input", [0, -1.8, 0], style.POSITIVE, w=5.4)
        self.play(FadeIn(instr))
        cap = caption("Instructions say what to do, but can leave the format open to interpretation.")
        self.play(FadeIn(cap))
        self.wait(5)
        self.play(FadeIn(ex1), FadeIn(ex2), FadeOut(cap), FadeIn(cap := caption("Two worked examples show the exact format, including an edge case.")))
        self.wait(5.5)
        self.play(FadeIn(new), FadeOut(cap), FadeIn(cap := caption("The model continues the pattern for the real input.")))
        self.wait(5)
        self.play(FadeOut(cap), FadeIn(caption("But the examples are tokens you pay for on every single call.")))
        self.wait(5)


class ChainOfThought(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("Step-by-step reasoning"))
        q = Text("A train leaves at 9:40 and the trip takes 2 h 35 min. Arrival?", font=style.FONT, color=style.FOREGROUND).scale(0.45).move_to([0, 1.8, 0])
        self.play(Write(q))
        cap = caption("Direct answer: a few tokens, fast, and easy to get wrong on multi-step arithmetic.")
        direct = Text("12:15", font=style.FONT, color=style.FOREGROUND).scale(0.7).move_to([-3.6, 0.2, 0])
        self.play(FadeIn(direct), FadeIn(cap))
        self.wait(5)
        steps = VGroup(*[Text(t, font=style.FONT, color=style.FOREGROUND).scale(0.4) for t in ["9:40 + 2 h = 11:40", "11:40 + 35 min = 12:15", "Answer: 12:15"]]).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([3.0, 0.2, 0])
        self.play(FadeIn(steps, lag_ratio=0.4), FadeOut(cap), FadeIn(cap := caption("Reasoning steps: more output tokens, but each step is easier to get right.")))
        self.wait(6)
        self.play(FadeOut(cap), FadeIn(cap := caption("It tends to help with dependent steps, and costs tokens and latency on every call.")))
        self.wait(5)
        self.play(FadeOut(cap), FadeIn(caption("Measure it on your own task. For simple lookups it only adds cost.")))
        self.wait(5)
