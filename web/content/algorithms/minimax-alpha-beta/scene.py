"""Explainer for minimax and alpha-beta. Render: ./run.sh render minimax-alpha-beta"""

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Circle, Create, Cross, FadeIn, FadeOut, Line, Scene, Text, VGroup


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class BackUpValues(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Minimax, then pruning", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        leaves = [3, 5, 2, 9, 1, 6]
        leaf_pos = [[-4 + i * 1.6, -1.6, 0] for i in range(6)]
        mid_pos = [[-3.2 + j * 3.2, 0.2, 0] for j in range(3)]
        root_pos = [0, 2.0, 0]
        node = lambda p, label, color=style.FOREGROUND: VGroup(Circle(0.32, color=color, stroke_width=3).move_to(p), Text(label, font=style.FONT, color=color).scale(0.4).move_to(p))
        edges = VGroup(*[Line(mid_pos[j], leaf_pos[2 * j + k], color=style.RULE) for j in range(3) for k in range(2)], *[Line(root_pos, mid_pos[j], color=style.RULE) for j in range(3)])
        leaf_nodes = VGroup(*[node(p, str(v)) for p, v in zip(leaf_pos, leaves)])
        self.play(Create(edges), FadeIn(leaf_nodes))
        cap = caption("The opponent (min) picks the smallest value among its replies")
        self.play(FadeIn(cap))
        mins = [min(leaves[2 * j], leaves[2 * j + 1]) for j in range(3)]
        mid_nodes = VGroup(*[node(p, str(v), style.NEGATIVE) for p, v in zip(mid_pos, mins)])
        self.play(FadeIn(mid_nodes, lag_ratio=0.3))
        new = caption("You (max) pick the largest of those: the best guaranteed outcome", style.POSITIVE)
        self.play(FadeOut(cap), FadeIn(new))
        cap = new
        self.play(FadeIn(node(root_pos, str(max(mins)), style.POSITIVE)))
        self.wait(1)
        new = caption("Alpha-beta: the third branch's first reply is 1 < 3, so its sibling can't matter")
        self.play(FadeOut(cap), FadeIn(new))
        self.play(Create(Cross(leaf_nodes[5], stroke_color=style.NEGATIVE, stroke_width=6)))
        self.wait(2.5)
