"""Assemble our test set: the GGA Practice Pack plus the LittleJS Arcade games in extra_games.json.

    python eval/test_set/build_pack.py          # writes practice_pack/testset (git-ignored)
    python eval/run_local_suite.py --practice-pack practice_pack/testset --games sokoban --minutes 1

Sources (download once):
    practice_pack/gga-practice-pack/   https://www.kaggle.com/datasets/teddybrown414/gga-practice-pack, version 2, unpacked
    practice_pack/littlejs-src/repo/   git clone -c core.autocrlf=false https://github.com/KilledByAPixel/LittleJSArcade,
                                       at the commit pinned in extra_games.json
Game files are copied unmodified; readers patch them in memory when the harness serves them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = HERE.parents[1] / "practice_pack"
HELDOUT = {"black_hole_square", "zero_volt_x", "canvas_td", "progress_knight"}   # extra games carry their own "set"
SHARED = ("dist/littlejs.release.js", "dist/box2d.wasm.js", "dist/box2d.wasm.wasm")
ARCADE = Path("Arcade/littlejs/web_build")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")     # ASCII: gga.spec reads with the locale


def reader_code(body: str) -> str:
    return "globalThis.__ggaGroundTruthRead=()=>{" + body + "};"


def extra_hooks(game_id: str, row: dict, source: bytes) -> list[dict]:
    """The reader hook of one LittleJS game; fails unless every anchor occurs exactly once."""
    if b"\r\n" in source:
        raise ValueError(f"{game_id}: CRLF line endings; clone LittleJSArcade with -c core.autocrlf=false")
    text = source.decode("utf-8")
    reader = reader_code(row["body"])
    replace = []
    for anchor, new in row["hooks"]:
        if text.count(anchor) != 1:
            raise ValueError(f"{game_id}: anchor occurs {text.count(anchor)} times: {anchor[:60]!r}")
        replace.append([anchor, new.replace("@READER@", reader)])
    return [{"path": (ARCADE / "games" / f"{row['file']}.html").as_posix(),
             "sha256": hashlib.sha256(source).hexdigest(), "replace": replace}]


def patch_pack(games: dict, readers: dict, changes: dict, assets: Path) -> None:
    """Drop the pack's unusable games and repair its faulty scoring, as listed in extra_games.json."""
    for game_id in changes["exclude"]:
        del games[game_id], readers[game_id]
    for game_id, patches in changes["patches"].items():
        hooks = readers[game_id]["hooks"]
        for file, anchor, new in patches:
            hook = next((h for h in hooks if h["path"].endswith(file)), None)
            if hook is None:                       # a file the pack's reader leaves alone
                path = next((assets / games[game_id]["entry"]).parents[1].rglob(Path(file).name))
                hook = {"path": path.relative_to(assets).as_posix(),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                hooks.append(hook)
            hook.setdefault("replace", []).append([anchor, new])
    for game_id, new in changes["rescore"].items():
        games[game_id]["description"] = new["description"]
        games[game_id]["scoring"]["metric"] = new["metric"]
        hook, = readers[game_id]["hooks"]
        hook["replace"] = [[new["anchor"], new["with"].replace("@READER@", reader_code(new["body"]))]]


def build(sources: Path = SOURCES, out: Path | None = None) -> dict[str, list[str]]:
    pack, repo = sources / "gga-practice-pack", sources / "littlejs-src" / "repo"
    out = out or sources / "testset"
    extra = _read(HERE / "extra_games.json")
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True).stdout.strip()
    if commit != extra["source"]["commit"]:
        raise ValueError(f"LittleJSArcade is at {commit[:8]}, not the pinned {extra['source']['commit'][:8]}")

    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(pack / "assets", out / "assets")
    shutil.copytree(pack / "licenses", out / "licenses")
    web = out / "assets" / ARCADE
    (web / "games").mkdir(parents=True)
    (web / "dist").mkdir()
    for rel in SHARED:
        shutil.copy2(repo / rel, web / rel)
    shutil.copytree(repo / "templates", web / "templates", ignore=shutil.ignore_patterns("*.html", "*.md"))
    (out / "licenses" / "littlejs-arcade").mkdir()
    shutil.copy2(repo / "LICENSE", out / "licenses" / "littlejs-arcade")

    games = _read(pack / "games.json")["games"]
    readers = _read(pack / "gga_practice" / "readers.json")
    patch_pack(games, readers, extra["pack"], out / "assets")
    sets = {"dev": [], "heldout": []}
    for game_id in games:
        sets["heldout" if game_id in HELDOUT else "dev"].append(game_id)
    for game_id, row in extra["games"].items():
        src = repo / "games" / f"{row['file']}.html"
        shutil.copy2(src, web / "games")
        games[game_id] = {"title": row["title"], "genre": row["genre"], "description": row["description"],
                          "controls": row["controls"], "split": "practice", "published": True,
                          "entry": (ARCADE / "games" / src.name).as_posix(), "scoring": row["scoring"],
                          "source": extra["source"]}
        readers[game_id] = {"aggregation": row.get("aggregation", "max"),
                            "hooks": extra_hooks(game_id, row, src.read_bytes())}
        sets[row["set"]].append(game_id)
    _write(out / "games.json", {"comment": "Test set built by eval/test_set/build_pack.py",
                                "default_viewport": [1600, 1000], "default_minutes": 10, "games": games})
    _write(out / "readers.json", readers)
    _write(out / "sets.json", sets)
    shutil.copy2(HERE / "pack_readers.py", out / "readers.py")
    for package in ("gga_eval", "patches"):
        shutil.copytree(HERE / package, out / package, ignore=shutil.ignore_patterns("__pycache__"))
    return sets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assemble the test set.")
    parser.add_argument("--sources", type=Path, default=SOURCES)
    parser.add_argument("--zip", action="store_true", help="also write gga-testset.zip, to upload as a private dataset")
    args = parser.parse_args()
    for name, ids in build(args.sources).items():
        print(f"{name} ({len(ids)}): {', '.join(ids)}")
    if args.zip:
        print(shutil.make_archive(str(args.sources / "gga-testset"), "zip", args.sources / "testset"))
