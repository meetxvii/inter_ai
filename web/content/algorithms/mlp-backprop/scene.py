"""Explainer scenes for MLP & backprop (storyboard agreed with the user, 2026-11-17).

    1. ForwardPass   ~20 s  ManimML forward pass through a 2-4-4-1 net
    2. ChainRule     ~30 s  one path w → z → a → L; local slopes multiply
    3. BackwardPass  ~25 s  orange error flows right to left, then weights update

Render: cd python && uv run inter-ai-render mlp-backprop [-q l]
"""

import inter_ai  # noqa: F401  (must come before manim_ml: applies the compat shim)
from inter_ai import style
from inter_ai.nn import edges, themed_network
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    AnimationGroup,
    Arrow,
    FadeIn,
    FadeOut,
    Indicate,
    LaggedStart,
    Line,
    RoundedRectangle,
    Scene,
    ShowPassingFlash,
    Text,
    VGroup,
    Write,
)

SIZES = [2, 4, 4, 1]


def caption(text: str, color=style.SOFT) -> Text:
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.55)


def title(text: str) -> Text:
    return Text(text, font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5)


def network_with_labels():
    net = themed_network(SIZES)
    net.scale(1.9)  # ManimML's scale() returns None, so no chaining
    net.shift(UP * 0.25)
    names = ["inputs", "hidden", "hidden", "output"]
    labels = VGroup(
        *[
            Text(name, font=style.FONT, color=style.MUTED).scale(0.32).next_to(layer, DOWN, buff=0.25)
            for name, layer in zip(names, net.input_layers)
        ]
    )
    return net, labels


def swap(scene: Scene, old: Text, new: Text) -> Text:
    scene.play(FadeOut(old, shift=UP * 0.1), FadeIn(new, shift=UP * 0.1), run_time=0.6)
    return new


class ForwardPass(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("Forward pass"))
        net, labels = network_with_labels()
        self.play(FadeIn(net), FadeIn(labels), run_time=1.2)

        cap = caption("Two numbers go in: the coordinates of one point")
        self.play(FadeIn(cap), Indicate(net.input_layers[0].node_group, color=style.POSITIVE), run_time=1.5)
        self.wait(1)
        cap = swap(self, cap, caption("Each unit takes a weighted sum, adds a bias, then applies a nonlinearity"))
        self.play(net.make_forward_pass_animation(), run_time=5)
        cap = swap(self, cap, caption("Layer by layer, until one number comes out"))
        self.play(Indicate(net.input_layers[-1].node_group, color=style.POSITIVE, scale_factor=1.6), run_time=1.5)
        out = Text("ŷ = 0.83", font=style.FONT, color=style.POSITIVE).scale(0.5).next_to(net.input_layers[-1], RIGHT, buff=0.35)
        self.play(Write(out))
        cap = swap(self, cap, caption("The output is the network's probability that the point is class 1"))
        self.wait(2.5)


class ChainRule(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("The chain rule along one path"))

        names = ["w", "z = w·x", "a = σ(z)", "L = −log a"]
        boxes = VGroup()
        for name in names:
            label = Text(name, font=style.FONT, color=style.FOREGROUND).scale(0.42)
            box = RoundedRectangle(corner_radius=0.12, width=max(1.3, label.width + 0.5), height=0.8, color=style.MUTED, stroke_width=2)
            boxes.add(VGroup(box, label))
        boxes.arrange(RIGHT, buff=1.15).shift(UP * 0.2)
        arrows = VGroup(*[Arrow(a.get_right(), b.get_left(), buff=0.08, color=style.MUTED, stroke_width=3) for a, b in zip(boxes[:-1], boxes[1:])])
        self.play(LaggedStart(*[FadeIn(b) for b in boxes], lag_ratio=0.2), FadeIn(arrows), run_time=1.5)

        cap = caption("Forward: with x = 0.5 and target y = 1, the values flow left to right")
        values = ["0.80", "0.40", "0.60", "0.51"]
        value_texts = VGroup(
            *[Text(v, font=style.FONT, color=style.POSITIVE).scale(0.42).next_to(b, DOWN, buff=0.25) for v, b in zip(values, boxes)]
        )
        self.play(FadeIn(cap))
        for i, vt in enumerate(value_texts):
            anims = [FadeIn(vt, shift=DOWN * 0.1)]
            if i > 0:
                anims.append(ShowPassingFlash(arrows[i - 1].copy().set_color(style.POSITIVE).set_stroke(width=6), time_width=0.6))
            self.play(*anims, run_time=0.7)
        self.wait(1)

        cap = swap(self, cap, caption("Each step knows its own local slope"))
        slopes = ["∂z/∂w = x = 0.5", "∂a/∂z = a(1−a) = 0.24", "∂L/∂a = −1/a = −1.67"]
        slope_texts = VGroup(
            *[Text(s, font=style.FONT, color=style.NEGATIVE).scale(0.32).next_to(arrow, UP, buff=0.35) for s, arrow in zip(slopes, arrows)]
        )
        self.play(LaggedStart(*[FadeIn(s, shift=UP * 0.1) for s in slope_texts], lag_ratio=0.4), run_time=2)
        self.wait(1.5)

        cap = swap(self, cap, caption("Backward: multiply the slopes from the loss back to the weight", style.NEGATIVE))
        for arrow in reversed(arrows):
            back = Line(arrow.get_end(), arrow.get_start()).set_stroke(style.NEGATIVE, width=6)
            self.play(ShowPassingFlash(back, time_width=0.7), run_time=0.7)
        result = Text("∂L/∂w = −1.67 × 0.24 × 0.5 = −0.20", font=style.FONT, color=style.NEGATIVE).scale(0.5).next_to(boxes, DOWN, buff=1.1)
        self.play(Write(result), run_time=1.5)
        self.wait(1)
        cap = swap(self, cap, caption("Negative slope: increasing w lowers the loss, so gradient descent raises it"))
        self.wait(2)
        cap = swap(self, cap, caption("Backprop does this for every weight at once, sharing the products along the way"))
        self.wait(2.5)


class BackwardPass(Scene):
    def construct(self):
        style.apply(self)
        self.add(title("Backward pass and update"))
        net, labels = network_with_labels()
        self.add(net, labels)

        cap = caption("A forward pass makes a prediction")
        self.play(FadeIn(cap))
        self.play(net.make_forward_pass_animation(), run_time=3)

        cap = swap(self, cap, caption("The error starts at the output: ŷ − y", style.NEGATIVE))
        self.play(Indicate(net.input_layers[-1].node_group, color=style.NEGATIVE, scale_factor=1.6), run_time=1.5)

        cap = swap(self, cap, caption("Each layer passes blame back through the same weights", style.NEGATIVE))
        for layer_edges in reversed(edges(net)):
            flashes = [
                ShowPassingFlash(Line(e.get_end(), e.get_start()).set_stroke(style.NEGATIVE, width=5), time_width=0.6)
                for e in layer_edges
            ]
            self.play(AnimationGroup(*flashes), run_time=1.3)
        self.wait(0.5)

        cap = swap(self, cap, caption("Then every weight steps downhill:  w ← w − η · ∂L/∂w"))
        # Illustrative new weights: sign → colour, size → thickness (same encoding as the playground).
        import random

        rng = random.Random(4)
        updates = []
        for layer_edges in edges(net):
            for e in layer_edges:
                w = rng.uniform(-1, 1)
                updates.append(e.animate.set_stroke(color=style.POSITIVE if w > 0 else style.NEGATIVE, width=0.8 + 3.2 * abs(w)))
        self.play(*updates, run_time=2)
        self.wait(1)
        cap = swap(self, cap, caption("Repeat for thousands of mini-batches and the boundary takes shape"))
        self.play(net.make_forward_pass_animation(), run_time=3)
        self.wait(1.5)
