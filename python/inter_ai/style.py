"""Shared visual language for Manim scenes. Keep in sync with web/app/globals.css."""

from __future__ import annotations

from manim import ManimColor

# Dark palette of web/app/globals.css. Colour is data, never decoration:
BACKGROUND = ManimColor("#11151b")
FOREGROUND = ManimColor("#e4e8ee")
SOFT = ManimColor("#a9b2c1")
MUTED = ManimColor("#7c8596")
RULE = ManimColor("#2a313c")

POSITIVE = ManimColor("#6fa6ff")  # class 1 · forward signal · positive weight
NEGATIVE = ManimColor("#ff8f57")  # class 0 · gradient / backward signal · negative weight

FONT = "DejaVu Sans"  # installed by default on Ubuntu; no LaTeX needed


def apply(scene) -> None:
    """Call at the top of ``construct`` to use the inter_ai background."""
    scene.camera.background_color = BACKGROUND
