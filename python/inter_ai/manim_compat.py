"""Make manim-ml 0.0.24 (2023) run on current Manim (>= 0.19).

manim-ml returns empty ``AnimationGroup()`` objects as "do nothing" animations in
20+ places. Manim >= 0.19 raises ``ValueError`` when an empty group begins. We
restore the old behaviour: an empty group is a zero-length no-op.

Patching is idempotent and happens on ``import inter_ai``.
"""

from __future__ import annotations

from manim.animation.composition import AnimationGroup, Succession

_FLAG = "_inter_ai_compat"


def _patch_animation_group() -> None:
    original = AnimationGroup.begin
    if getattr(original, _FLAG, False):
        return

    def begin(self: AnimationGroup) -> None:
        if not self.animations:
            self.anim_group_time = 0.0  # read by AnimationGroup.interpolate
            return
        original(self)

    setattr(begin, _FLAG, True)
    AnimationGroup.begin = begin  # type: ignore[method-assign]


def _patch_succession() -> None:
    original = Succession.begin
    if getattr(original, _FLAG, False):
        return

    def begin(self: Succession) -> None:
        if not self.animations:
            self.update_active_animation(0)  # index past the end -> no active animation
            return
        original(self)

    setattr(begin, _FLAG, True)
    Succession.begin = begin  # type: ignore[method-assign]


_patch_animation_group()
_patch_succession()
