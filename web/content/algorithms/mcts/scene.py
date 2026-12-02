"""Explainer for MCTS. Render: ./run.sh render mcts"""

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Circle, Create, DashedLine, FadeIn, FadeOut, Line, Scene, Text, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class FourPhases(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("One MCTS iteration", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        pos = {"r": [0, 2.2, 0], "a": [-2.2, 0.9, 0], "b": [0, 0.9, 0], "c": [2.2, 0.9, 0], "b1": [-0.8, -0.4, 0], "b2": [0.8, -0.4, 0]}
        stats = {"r": "12", "a": "3", "b": "7", "c": "2", "b1": "4", "b2": "3"}
        edges = [("r", "a"), ("r", "b"), ("r", "c"), ("b", "b1"), ("b", "b2")]
        nodes = {k: VGroup(Circle(0.3, color=style.MUTED, stroke_width=3).move_to(p), Text(stats[k], font=style.FONT, color=style.FOREGROUND).scale(0.35).move_to(p)) for k, p in pos.items()}
        self.play(*[Create(Line(pos[a], pos[b], color=style.RULE)) for a, b in edges], *[FadeIn(n) for n in nodes.values()])
        cap = caption("1. Select: follow the best mix of 'winning' and 'rarely tried' (UCT)", style.POSITIVE)
        self.play(FadeIn(cap))
        self.play(*[nodes[k][0].animate.set_color(style.POSITIVE) for k in ("r", "b", "b1")], run_time=1)
        new_pos = [-0.8, -1.7, 0]
        new = caption("2. Expand: add one new move to the tree")
        self.play(FadeOut(cap), FadeIn(new))
        cap = new
        leaf = Circle(0.3, color=style.POSITIVE, stroke_width=3).move_to(new_pos)
        self.play(Create(Line(pos["b1"], new_pos, color=style.RULE)), Create(leaf))
        new = caption("3. Simulate: play random moves to the end of the game")
        self.play(FadeOut(cap), FadeIn(new))
        cap = new
        rollout = DashedLine(new_pos, [-0.8, -3.0, 0], color=style.MUTED)
        self.play(Create(rollout), FadeIn(Text("win", font=style.FONT, color=style.POSITIVE).scale(0.4).next_to(rollout, LEFT)))
        new = caption("4. Backpropagate: add the result to every node on the path. Repeat thousands of times.", style.POSITIVE)
        self.play(FadeOut(cap), FadeIn(new))
        self.play(*[nodes[k][0].animate.set_fill(style.POSITIVE, opacity=0.35) for k in ("b1", "b", "r")], leaf.animate.set_fill(style.POSITIVE, opacity=0.35), run_time=1.2)
        self.wait(2.5)
