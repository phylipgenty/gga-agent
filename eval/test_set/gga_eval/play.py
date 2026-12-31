"""Plays test-set games with the competition's own gateway, against an agent served on a local port.

Started by runner.py in its own process, so the browser and the agent do not share an interpreter, as
in the competition. Timing, transport, refusals, crash replay and scoring are all the gateway's; this
file only points it at our games and keeps each game's result as soon as it ends.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

PACK = Path(__file__).resolve().parents[1]


def _link(target: Path, link: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:                                # Windows without the symlink privilege
        import _winapi
        _winapi.CreateJunction(str(target), str(link))


def make_root(harness: Path, pack: Path, root: Path) -> None:
    """A harness folder that holds our games: its code copied, our assets linked, names withheld."""
    root.mkdir(parents=True)
    shutil.copytree(harness / "gga", root / "gga", ignore=shutil.ignore_patterns("__pycache__"))
    # browser.py imports this module for any game with a reader; the dataset ships neither.
    (root / "gga" / "readers" / "pause.py").write_text(
        "def pause_input_script(game_id):\n    return None\n\n\ndef without_pause(reader):\n    return reader\n")
    _link((pack / "assets").resolve(), root / "assets")
    registry = json.loads((pack / "games.json").read_text(encoding="utf-8"))
    for row in registry["games"].values():
        row["published"] = False                   # the agent sees only the brief, as in a hidden game
    (root / "games.json").write_text(json.dumps(registry))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--harness", type=Path, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--games", required=True, help="comma-separated ids, played in this order")
    ap.add_argument("--minutes", required=True)
    ap.add_argument("--salt", required=True, help="seeds the games' randomness")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    root = Path(tempfile.mkdtemp(prefix="gga_eval_")) / "root"   # not in --out: Kaggle saves that folder
    make_root(args.harness, PACK, root)
    # The gateway reads these once, when it is imported.
    os.environ.update(GGA_ROOT=str(root), GGA_GAMES=args.games, GGA_MINUTES=args.minutes, GGA_SEED_SALT=args.salt)
    sys.path.insert(0, str(args.harness))
    from kaggle_evaluation.gga_gateway import GGAGateway

    class EvalGateway(GGAGateway):
        @staticmethod
        def _stop_and_score(game, game_id, result):
            GGAGateway._stop_and_score(game, game_id, result)
            result["raw_best"] = game.best_value

        @staticmethod
        def _log_game_end(result, game_elapsed_s):
            GGAGateway._log_game_end(result, game_elapsed_s)
            with (args.out / "games.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(result, default=str) + "\n")

    gateway = EvalGateway()
    sys.path.insert(0, str(PACK))
    import gga.readers
    from readers import READERS                    # the pack's readers.py
    gga.readers.READERS.update(READERS)
    gateway._attach_client(gateway.server_names[0], args.port)
    os.chdir(args.out)                             # the gateway writes gga_run_details.json here
    for _ in gateway.generate_game_results():
        pass


if __name__ == "__main__":
    main()
