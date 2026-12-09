"""Every code snippet shown in the web code panel must run, and every scene must import."""

from __future__ import annotations

import importlib.util
import os
import re
import runpy
from pathlib import Path

import pytest

ALGORITHMS = Path(__file__).resolve().parents[2] / "web" / "content" / "algorithms"
SNIPPETS = sorted(ALGORITHMS.glob("*/code/*.py"))
SCENES = sorted(ALGORITHMS.glob("*/scene.py"))
OPTIONAL = ("torch", "langchain", "langgraph", "google.adk", "google.genai", "mem0")  # heavy deps: skip when not installed


def _id(path: Path) -> str:
    return path.relative_to(ALGORITHMS).as_posix()


@pytest.mark.parametrize("path", SNIPPETS, ids=_id)
def test_snippet_runs(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = path.read_text()
    for module in OPTIONAL:
        if re.search(rf"^\s*(import|from)\s+{module}\b", source, re.M):
            pytest.importorskip(module)
    if re.match(r"#\s*requires:\s*GEMINI_API_KEY", source) and not os.environ.get("GEMINI_API_KEY"):
        pytest.skip("needs GEMINI_API_KEY")
    monkeypatch.chdir(path.parent)
    runpy.run_path(str(path), run_name="__main__")


@pytest.mark.parametrize("path", SCENES, ids=_id)
def test_scene_imports(path: Path) -> None:
    spec = importlib.util.spec_from_file_location(f"scene_{path.parent.name}", path)
    assert spec and spec.loader
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
