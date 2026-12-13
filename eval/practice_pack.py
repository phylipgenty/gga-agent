"""In-memory helpers for hidden-leaderboard mode (`as_hidden=True`) and external practice packs.

Lets `eval/run_local_suite.py` evaluate against:
1. The built-in Kaggle public games with `game_id`, `title`, and `genre` withheld (`published=False`).
2. External GGA-compatible practice packs (e.g. the 14-game `gga-practice-pack`) without modifying `kaggle_data/`.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any


def _strip_published(games: dict[str, Any]) -> dict[str, Any]:
    return {gid: dataclasses.replace(spec, published=False) for gid, spec in games.items()}


def apply_hidden_mode() -> None:
    """Wrap `gga.spec.load_games` (and `gga.game.load_games`) so every game runs with `published=False`."""
    import gga.game
    import gga.spec

    if getattr(gga.spec.load_games, "_gga_hidden_wrapped", False):
        return

    original_load = gga.spec.load_games

    def _hidden_load_games(path: Path | None = None) -> dict[str, Any]:
        target = gga.spec.GAMES_JSON if path is None else path
        return _strip_published(original_load(target))

    _hidden_load_games._gga_hidden_wrapped = True  # type: ignore[attr-defined]
    gga.spec.load_games = _hidden_load_games
    gga.game.load_games = _hidden_load_games


def list_pack_games(pack_dir: Path) -> list[str]:
    """Return sorted game IDs declared in `<pack_dir>/games.json`."""
    games_json = Path(pack_dir) / "games.json"
    if not games_json.is_file():
        raise FileNotFoundError(f"Practice pack missing games.json at {games_json}")
    data = json.loads(games_json.read_text(encoding="utf-8"))
    games = data.get("games")
    if not isinstance(games, dict):
        raise ValueError(f"Invalid games.json format at {games_json}: expected top-level 'games' dict")
    return sorted(games.keys())


def _load_pack_readers(pack_dir: Path) -> int:
    """Load optional `READERS` dict from `<pack_dir>/readers.py` or `<pack_dir>/readers/__init__.py`."""
    import gga.readers

    candidates = [
        pack_dir / "readers" / "__init__.py",
        pack_dir / "readers.py",
    ]
    loaded = 0
    for reader_file in candidates:
        if not reader_file.is_file():
            continue
        spec = importlib.util.spec_from_file_location("gga_external_pack_readers", reader_file)
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        sys.modules["gga_external_pack_readers"] = mod
        spec.loader.exec_module(mod)
        pack_readers = getattr(mod, "READERS", None)
        if isinstance(pack_readers, dict):
            gga.readers.READERS.update(pack_readers)
            loaded += len(pack_readers)
        break
    return loaded


def configure_practice_pack(pack_dir: str | Path, *, as_hidden: bool = True) -> list[str]:
    """Mount an external practice pack (`games.json` + `assets/`) into `gga.spec` in memory."""
    import gga.browser
    import gga.game
    import gga.spec

    root = Path(pack_dir).resolve()
    games_json = root / "games.json"
    assets_dir = root / "assets"
    if not games_json.is_file():
        raise FileNotFoundError(f"Practice pack missing games.json: {games_json}")
    if not assets_dir.is_dir():
        raise FileNotFoundError(f"Practice pack missing assets/ directory: {assets_dir}")

    gga.spec.REPO = root
    gga.spec.ASSETS = assets_dir
    gga.spec.GAMES_JSON = games_json
    gga.browser.ASSETS = assets_dir

    # Rebind load_games default path to the practice pack's games.json
    base_load = gga.spec.load_games

    def _pack_load_games(path: Path | None = None) -> dict[str, Any]:
        target = games_json if path is None else path
        games = base_load(target)
        return _strip_published(games) if as_hidden else games

    gga.spec.load_games = _pack_load_games
    gga.game.load_games = _pack_load_games

    # Ensure pause stub exists if the external pack supplies score readers
    from eval.score_readers.gga_readers import install_local_readers

    install_local_readers()
    _load_pack_readers(root)
    return list_pack_games(root)
