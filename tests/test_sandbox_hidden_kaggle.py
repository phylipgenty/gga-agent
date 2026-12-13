"""Tests for AST-hardened SandboxedController, hidden-mode/practice-pack eval, and Kaggle notebook generator."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eval.practice_pack import apply_hidden_mode, list_pack_games
from generate_kaggle_notebook import generate_notebook
from gga_team.coach import SandboxedController, SandboxedControllerError


def test_sandbox_terminates_infinite_loop_cleanly_without_zombie_threads() -> None:
    threads_before = threading.active_count()
    ctrl = SandboxedController(
        "def decide(state):\n"
        "    i = 0\n"
        "    while True:\n"
        "        try:\n"
        "            i += 1\n"
        "        except:\n"
        "            pass\n",
        timeout_ms=15.0,
        max_errors=1,
        max_ticks=500,
    )
    t0 = time.perf_counter()
    res = ctrl.decide({"step": 1})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert res is None
    assert ctrl.disabled is True
    assert elapsed_ms < 200.0
    # Give OS a moment to reap the exited thread; no runaway loop should remain alive
    time.sleep(0.03)
    assert threading.active_count() <= threads_before


def test_sandbox_blocks_large_range_huge_pow_and_class_def() -> None:
    with pytest.raises(SandboxedControllerError):
        SandboxedController("class Evil:\n    pass\ndef decide(s): return None\n")

    with pytest.raises(SandboxedControllerError):
        SandboxedController("def decide(s):\n    return 2 ** 100000\n")

    ctrl = SandboxedController(
        "def decide(s):\n    return len(range(1000000))\n",
        timeout_ms=25.0,
        max_errors=1,
    )
    assert ctrl.decide({}) is None
    assert ctrl.disabled is True


def test_practice_pack_list_and_hidden_mode_strip_published(tmp_path: Path) -> None:
    pack_dir = tmp_path / "mock_practice_pack"
    (pack_dir / "assets").mkdir(parents=True)
    (pack_dir / "games.json").write_text(
        json.dumps(
            {
                "default_viewport": [800, 600],
                "default_minutes": 5,
                "games": {
                    "game_b": {
                        "title": "Game B",
                        "genre": "Puzzle",
                        "description": "Solve puzzles.",
                        "entry": "b/index.html",
                        "published": True,
                    },
                    "game_a": {
                        "title": "Game A",
                        "genre": "Arcade",
                        "description": "Dodge lasers.",
                        "entry": "a/index.html",
                        "published": True,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    assert list_pack_games(pack_dir) == ["game_a", "game_b"]

    import gga.spec

    orig_load = gga.spec.load_games
    try:
        apply_hidden_mode()
        loaded = gga.spec.load_games(pack_dir / "games.json")
        assert all(spec.published is False for spec in loaded.values())
    finally:
        gga.spec.load_games = orig_load


def test_generate_kaggle_notebook_produces_valid_ipynb(tmp_path: Path) -> None:
    bundle = tmp_path / "agent.py"
    ipynb = tmp_path / "submission.ipynb"
    out = generate_notebook(output_ipynb=ipynb, agent_bundle_path=bundle, inline_agent=True)

    assert out.is_file()
    nb = json.loads(out.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 5

    # Every code cell must be syntactically valid Python
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"<nb_cell_{idx}>", "exec")
