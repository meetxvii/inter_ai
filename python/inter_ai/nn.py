"""ManimML networks in the inter_ai palette.

ManimML reads colours from default arguments fixed at import time, so we pass
them explicitly and recolour the edges and pass-animation dots after
construction.
"""

from __future__ import annotations

from manim_ml.neural_network import FeedForwardLayer, NeuralNetwork

from inter_ai import style


def themed_network(
    sizes: list[int],
    *,
    node_radius: float = 0.11,
    node_spacing: float = 0.38,
    layer_spacing: float = 0.75,
    edge_width: float = 1.6,
) -> NeuralNetwork:
    layers = [
        FeedForwardLayer(
            n,
            node_radius=node_radius,
            node_spacing=node_spacing,
            node_color=style.FOREGROUND,
            node_outline_color=style.FOREGROUND,
            rectangle_color=style.RULE,
            rectangle_fill_color=style.BACKGROUND,
            animation_dot_color=style.POSITIVE,
        )
        for n in sizes
    ]
    network = NeuralNetwork(layers, layer_spacing=layer_spacing)
    for conn in network.connective_layers:
        if hasattr(conn, "edges"):
            conn.edges.set_stroke(color=style.MUTED, width=edge_width)
        conn.animation_dot_color = style.POSITIVE
    return network


def edges(network: NeuralNetwork):
    """All edge Lines, layer by layer (input side first)."""
    return [conn.edges for conn in network.connective_layers if hasattr(conn, "edges")]
