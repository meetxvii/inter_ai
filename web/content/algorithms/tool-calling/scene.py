"""Explainer scenes for tool calling. Render: ./run.sh render tool-calling

Colour is data: blue = the forward request path (model -> tool), orange = a failure.
"""

import inter_ai  # noqa: F401  (must come before manim_ml: applies the compat shim)
from inter_ai import style
from manim import DOWN, LEFT, RIGHT, UP, Arrow, Create, FadeIn, FadeOut, RoundedRectangle, Scene, Text, VGroup, Write


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


def title(text):
    return Text(text, font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5)


def box(label, pos, color=style.SOFT, w=2.2):
    rect = RoundedRectangle(corner_radius=0.12, width=w, height=0.85, color=color, stroke_width=3)
    text = Text(label, font=style.FONT, color=style.FOREGROUND).scale(0.4)
    group = VGroup(rect, text)
    group.move_to(pos)
    return group


def arrow(a, b, color=style.SOFT, label=None, up=0.0):
    arr = Arrow(a.get_right() + [0, up, 0], b.get_left() + [0, up, 0], buff=0.1, color=color, stroke_width=3, max_tip_length_to_length_ratio=0.15)
    if not label:
        return arr
    tag = Text(label, font=style.FONT, color=color).scale(0.32).next_to(arr, UP, buff=0.08)
    return VGroup(arr, tag)


class ToolCallLoop(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("The tool-calling loop"))
        user, model, tool = box("User", [-4.6, 0.3, 0]), box("Model", [0, 0.3, 0]), box("Your code", [4.6, 0.3, 0])
        self.play(FadeIn(user), FadeIn(model), FadeIn(tool))
        cap = caption("The model cannot call anything itself. It can only ask.")
        self.play(FadeIn(cap))
        self.wait(2)

        a1 = arrow(user, model, label="prompt + tool schemas")
        self.play(Create(a1), FadeOut(cap), FadeIn(c := caption("Every turn sends the question and the descriptions of every tool.")))
        self.wait(2.5)
        a2 = arrow(model, tool, style.POSITIVE, label='get_weather(city="Paris")')
        self.play(Create(a2), FadeOut(c), FadeIn(c := caption("The model replies with a structured request, not an answer.", style.POSITIVE)))
        self.wait(2.5)
        a3 = arrow(tool, model, style.SOFT, label="18C, light rain", up=-0.35)
        self.play(Create(a3), FadeOut(c), FadeIn(c := caption("Your code runs the function and sends the result back as a new message.")))
        self.wait(2.5)
        a4 = Text("It's 18C and raining in Paris.", font=style.FONT, color=style.FOREGROUND).scale(0.42).next_to(model, UP, buff=0.9)
        self.play(Write(a4), FadeOut(c), FadeIn(c := caption("The model reads the result and answers. Two model turns, one tool call.")))
        self.wait(3)
        self.play(FadeOut(c), FadeIn(caption("Every turn re-sends the whole conversation. Long loops cost more each step.")))
        self.wait(3.5)


class ParallelCalls(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("Parallel calls"))
        model = box("Model", [-4.2, 0, 0])
        t1, t2 = box("get_weather Tokyo", [2.2, 1.1, 0], w=3.6), box("get_weather Cairo", [2.2, -1.1, 0], w=3.6)
        self.play(FadeIn(model), FadeIn(t1), FadeIn(t2))
        cap = caption("Two independent questions can go out in the same turn.")
        self.play(FadeIn(cap))
        out1 = Arrow(model.get_right(), t1.get_left(), buff=0.1, color=style.POSITIVE, stroke_width=3)
        out2 = Arrow(model.get_right(), t2.get_left(), buff=0.1, color=style.POSITIVE, stroke_width=3)
        self.play(Create(out1), Create(out2))
        self.wait(2.5)
        self.play(FadeOut(cap), FadeIn(cap := caption("Your code can run both at once, then returns both results together.")))
        self.wait(3)
        calc = box("calculate (24+33)/2", [2.2, 0, 0], w=3.6)
        self.play(FadeOut(t1), FadeOut(t2), FadeOut(out1), FadeOut(out2), FadeIn(calc), FadeOut(cap))
        self.play(Create(Arrow(model.get_right(), calc.get_left(), buff=0.1, color=style.POSITIVE, stroke_width=3)), FadeIn(cap := caption("The average needs both results first, so it must wait for the next turn.")))
        self.wait(3.5)
        self.play(FadeOut(cap), FadeIn(caption("Dependent calls run in sequence. Independent ones run in parallel.")))
        self.wait(3)


class ErrorRecovery(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("When a tool fails"))
        model, tool = box("Model", [-3.6, 0.4, 0]), box("get_time", [3.6, 0.4, 0])
        self.play(FadeIn(model), FadeIn(tool))
        a1 = arrow(model, tool, style.POSITIVE, label='city="Tokio"')
        self.play(Create(a1), FadeIn(c := caption("The user misspelt the city, and the model copied it.")))
        self.wait(2.5)
        err = Text("x  Unknown city 'Tokio'. Supported: Paris, Tokyo, Cairo, Lima.", font=style.FONT, color=style.NEGATIVE).scale(0.36).next_to(tool, DOWN, buff=0.7)
        self.play(Write(err), FadeOut(c), FadeIn(c := caption("The tool returns an error as text. It does not crash the loop.", style.NEGATIVE)))
        self.wait(3)
        back = arrow(tool, model, style.NEGATIVE, up=-0.35)
        self.play(Create(back), FadeOut(c), FadeIn(c := caption("A clear error message is the model's only clue. Vague errors cause retry loops.")))
        self.wait(3.5)
        self.play(FadeOut(a1), FadeOut(back), FadeOut(err))
        a2 = arrow(model, tool, style.POSITIVE, label='city="Tokyo"')
        self.play(Create(a2), FadeOut(c), FadeIn(c := caption("It fixes the argument and retries. Cap the number of turns so it cannot loop forever.")))
        self.wait(4)
        ok = Text("21:00", font=style.FONT, color=style.FOREGROUND).scale(0.5).next_to(tool, DOWN, buff=0.7)
        self.play(Write(ok), FadeOut(c), FadeIn(caption("Success on the second try. Costs: two extra model turns.")))
        self.wait(3)
