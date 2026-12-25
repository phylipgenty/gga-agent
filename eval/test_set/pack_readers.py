"""Score readers of the assembled test set. build_pack.py copies this file to the pack's root as
readers.py, where eval.practice_pack loads it; the definitions are data in readers.json."""
import json
from pathlib import Path

from gga.state import Hook, Reader, reader_js


def _build() -> dict:
    spec = json.loads(Path(__file__).with_name("readers.json").read_text(encoding="utf-8"))
    return {
        game_id: Reader(
            game_id,
            tuple(Hook(h["path"], h["sha256"], replace=tuple(map(tuple, h.get("replace", ()))),
                       append=reader_js(h["body"]) if h.get("body") else "") for h in row["hooks"]),
            aggregation=row.get("aggregation", "max"), note=row.get("note", ""))
        for game_id, row in spec.items()
    }


READERS = _build()
