"""Explainer for LSTMs. Render: ./run.sh render lstm-gru"""

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Arrow, Circle, FadeIn, FadeOut, Line, Scene, Text, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class ConveyorBelt(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("The LSTM's memory lane", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        belt = Line([-6, 1.2, 0], [6, 1.2, 0], color=style.POSITIVE, stroke_width=8)
        label = Text("cell state c", font=style.FONT, color=style.POSITIVE).scale(0.4).next_to(belt, UP, buff=0.15).to_edge(LEFT, buff=0.6)
        cap = caption("The cell state runs straight through time, like a conveyor belt")
        self.play(FadeIn(belt), FadeIn(label), FadeIn(cap))
        gates = [("forget ×", -2.5, "Forget gate: multiply by a number near 1 to keep, near 0 to erase"), ("input +", 0.5, "Input gate: add new information, only when it matters"), ("output", 3.5, "Output gate: decide how much of the memory to reveal as h")]
        for name, x, text in gates:
            g = VGroup(Circle(0.38, color=style.FOREGROUND, stroke_width=3).move_to([x, 1.2, 0]), Text(name, font=style.FONT, color=style.FOREGROUND).scale(0.32).move_to([x, 0.2, 0]))
            new = caption(text)
            self.play(FadeIn(g), FadeIn(Arrow([x, -0.6, 0], [x, 0.8, 0], color=style.RULE, buff=0)), FadeOut(cap), FadeIn(new), run_time=1)
            cap = new
            self.wait(1)
        self.play(FadeOut(cap), FadeIn(caption("Updates are additions, so gradients flow along the belt without fading", style.POSITIVE)))
        self.wait(2.5)
