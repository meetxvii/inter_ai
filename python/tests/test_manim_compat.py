"""The ManimML shim must turn empty animation groups into no-ops."""

import inter_ai  # noqa: F401  (applies the shim)
from manim import AnimationGroup, Succession


def test_empty_animation_group_is_noop():
    group = AnimationGroup()
    group.begin()
    group.interpolate(0.5)
    group.finish()


def test_empty_succession_is_noop():
    seq = Succession()
    seq.begin()
    seq.interpolate(0.5)
    seq.finish()
