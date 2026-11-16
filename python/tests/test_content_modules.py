"""Every code snippet shown in the web code panel must run, and every scene must import."""

from __future__ import annotations

import importlib.util
import re
import runpy
from pathlib import Path

import pytest

ALGORITHMS = Path(__file__).resolve().parents[2] / "web" / "content" / "algorithms"
SNIPPETS = sorted(ALGORITHMS.glob("*/code/*.py"))
SCENES = sorted(ALGORITHMS.glob("*/scene.py"))
OPTIONAL = ("torch",)  # heavy deps: skip snippets that need them when not installed


def _id(path: Path) -> str:
    return path.relative_to(ALGORITHMS).as_posix()


@pytest.mark.parametrize("path", SNIPPETS, ids=_id)
def test_snippet_runs(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = path.read_text()
    for module in OPTIONAL:
        if re.search(rf"^\s*(import|from)\s+{module}\b", source, re.M):
            pytest.importorskip(module)
    monkeypatch.chdir(path.parent)
    runpy.run_path(str(path), run_name="__main__")


@pytest.mark.parametrize("path", SCENES, ids=_id)
def test_scene_imports(path: Path) -> None:
    spec = importlib.util.spec_from_file_location(f"scene_{path.parent.name}", path)
    assert spec and spec.loader
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
