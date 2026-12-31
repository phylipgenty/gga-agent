"""Score an agent on our test set from a Kaggle notebook. Nothing here is part of a submission.

    runner.run(games="smoke", minutes=1)      # a few games, to check that everything works
    runner.run(games="dev", minutes=5)        # the number we compare versions by

The agent is loaded as in a submission, by GGAInferenceServer from /kaggle/working/agent.py; play.py
then plays every game against it with the competition's gateway. Output, in <work>/eval/<label>/:
results.csv (a row per game), model_calls.csv (a row per model call), summary.json, gateway logs and record/
(recorder.py: what the agent did in each dev game). All of it is also in <work>/eval-<label>.zip.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from .recorder import Recorder

PACK = Path(__file__).resolve().parents[1]
SMOKE = ("sokoban", "froggit", "space_huggers", "bounce_back")   # the last two are the heaviest to render
MIN_SPEED = 0.25      # games rendering at this share of real time or faster are played to the end
COLUMNS = ("repeat", "game_id", "normalized_score", "raw_best", "status", "steps", "action_errors", "dropped",
           "elapsed_s", "speed", "cut_short_at_s", "cpus", "replayed")


class IdleAgent:
    """Presses nothing: its scores are the games' floors."""

    def step(self, obs, tools):
        from gga.protocol import Action
        return Action("skip", {})


def setup_browser(harness: Path) -> None:
    """Chromium, Playwright and a virtual display from the competition's kit (for a notebook that has none yet)."""
    kit = harness / "kit"
    subprocess.run(f"cp -r {kit}/browsers /tmp && chmod -R +x /tmp/browsers && dpkg -i {kit}/debs/*.deb > /dev/null 2>&1",
                   shell=True, check=False)
    subprocess.run(f"{sys.executable} -m pip install -q --no-index --find-links {kit}/wheels playwright",
                   shell=True, check=True)
    subprocess.Popen(["Xvfb", ":99", "-screen", "0", "1920x1080x24"], stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL)
    os.environ.update(DISPLAY=":99", PLAYWRIGHT_BROWSERS_PATH="/tmp/browsers")


def find_harness(root: Path = Path("/kaggle/input")) -> Path:
    return next(p.parents[1] for p in root.rglob("gga/protocol.py") if (p.parents[1] / "kaggle_evaluation").is_dir())


def select(games: str | list[str]) -> list[str]:
    """Game ids from a set name ("smoke", "dev", "heldout", "all") or a list of ids."""
    sets = json.loads((PACK / "sets.json").read_text(encoding="utf-8"))
    sets.update(smoke=list(SMOKE), all=sets["dev"] + sets["heldout"])
    ids = sets[games] if isinstance(games, str) else list(games)
    unknown = set(ids) - set(sets["all"])
    if unknown or not ids:
        raise ValueError(f"unknown games: {sorted(unknown)}" if unknown else "no games selected")
    return ids


def quantiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(values)
    return {"n": len(ordered), "p50": round(statistics.median(ordered), 3),
            "p90": round(ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))], 3), "max": round(ordered[-1], 3)}


def time_model(client, calls: list[dict]) -> None:
    """Record every client.generate(system, images, text, prefill, max_new, mode, ...) call."""
    original = client.generate

    def timed(*args, **kwargs):
        mode = kwargs.get("mode", args[5] if len(args) > 5 else "?")
        images = kwargs.get("images", args[1] if len(args) > 1 else None)
        started, ok = time.perf_counter(), False
        try:
            out = original(*args, **kwargs)
            ok = True
            return out
        finally:
            calls.append({"mode": str(mode), "images": len(images or ()), "ok": ok,
                          "seconds": round(time.perf_counter() - started, 3)})

    client.generate = timed


def time_steps(agent, seconds: list[float]) -> None:
    original = agent.step

    def timed(obs, tools):
        started = time.perf_counter()
        try:
            return original(obs, tools)
        finally:
            seconds.append(time.perf_counter() - started)

    agent.step = timed


def slack_s(minutes: float) -> int:
    """Wall time a game may take beyond its length (the gateway's GGA_PER_GAME_SLACK_S; its own default, 240 s,
    would cut short a 5-minute game that renders slower than 0.59 of real time)."""
    return int(minutes * 60 * (1 / MIN_SPEED - 1)) + 240


def read_games(path: Path, repeat: int) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else ():
        r = json.loads(line)
        render = r.get("render_stats") or {}
        rows.append({**{k: r.get(k) for k in COLUMNS}, "repeat": repeat, "replayed": "first_attempt" in r,
                     "speed": render.get("speed"), "cut_short_at_s": render.get("wall_capped_s"),
                     "cpus": render.get("cpus")})
    return rows


def summarize(rows: list[dict], ids: list[str], repeats: int, calls: list[dict], steps: list[float]) -> dict:
    """Games that never finished count as 0, so a broken run cannot look better than a whole one."""
    means = [sum(r["normalized_score"] for r in rows if r["repeat"] == k) / len(ids) for k in range(repeats)]
    heldout = set(json.loads((PACK / "sets.json").read_text(encoding="utf-8"))["heldout"])
    by_set = {name: sum(r["normalized_score"] for r in rows if r["game_id"] in part) / (len(part) * repeats)
              for name, part in (("dev", set(ids) - heldout), ("heldout", set(ids) & heldout)) if part}
    return {
        "mean": round(statistics.fmean(means), 4), "set_means": {k: round(v, 4) for k, v in by_set.items()}, "repeat_means": [round(m, 4) for m in means],
        "games": len(ids), "repeats": repeats, "missing": repeats * len(ids) - len(rows),
        "not_ok": sorted({r["game_id"] for r in rows if r["status"] != "ok"}),
        "slow": sorted({r["game_id"] for r in rows if (r["speed"] or 1.0) < 0.95}),
        "cut_short": sorted({r["game_id"] for r in rows if r["cut_short_at_s"] is not None}),
        "cpus": sorted({r["cpus"] for r in rows if r["cpus"]}),
        "speed_unknown": sum(r["speed"] is None for r in rows),      # e.g. on Windows, where the harness cannot tell
        "agent_step_s": quantiles(steps),
        "model_call_s": {f"{mode}, {images} image(s)": quantiles([c["seconds"] for c in calls
                                                                  if (c["mode"], c["images"]) == (mode, images)])
                         for mode, images in sorted({(c["mode"], c["images"]) for c in calls})},
        "model_call_errors": sum(not c["ok"] for c in calls),
    }


def _write_csv(path: Path, rows: list[dict], columns) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, columns)
        writer.writeheader()
        writer.writerows(rows)


def run(games: str | list[str] = "dev", minutes: float = 5, repeats: int = 1, label: str | None = None,
        clients: tuple = (), probe=None, harness: Path | None = None, work: Path = Path("/kaggle/working")) -> dict:
    """Play the games and report. clients: every object whose generate() calls the model, to time the calls.
    probe(agent): a dict of the agent's own notes, recorded with its actions in dev games."""
    ids = select(games)
    harness = Path(harness) if harness else find_harness()
    out = Path(work) / "eval" / (label or f"{games if isinstance(games, str) else 'custom'}-{minutes:g}min")
    out.mkdir(parents=True)                        # an existing label is an error: never mix two runs
    if str(harness) not in sys.path:
        sys.path.insert(0, str(harness))
    from kaggle_evaluation.gga import gga_inference_server as served

    server = served.GGAInferenceServer()
    calls: list[dict] = []
    steps: list[float] = []
    time_steps(served._agent, steps)
    registry = json.loads((PACK / "games.json").read_text(encoding="utf-8"))["games"]
    recorder = Recorder(out / "record", {registry[g]["description"]: g for g in ids if g not in select("heldout")}, probe)
    recorder.wrap(served._agent)
    originals = [(client, client.generate) for client in clients]
    for client in clients:
        time_model(client, calls)
    server.server.start()
    server._started = True
    rows: list[dict] = []
    began = time.monotonic()
    try:
        for k in range(repeats):
            part = out / f"repeat{k}"
            part.mkdir()
            with (part / "gateway.log").open("w", encoding="utf-8") as log:
                proc = subprocess.Popen(
                    [sys.executable, str(Path(__file__).with_name("play.py")), "--harness", str(harness),
                     "--port", str(server.port), "--games", ",".join(ids), "--minutes", str(minutes),
                     "--salt", f"gga-eval-{k}", "--out", str(part)],
                    stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
                                                               "GGA_PER_GAME_SLACK_S": str(slack_s(minutes))})
                code = proc.wait()
            rows += read_games(part / "games.jsonl", k)
            if code:
                print(f"repeat {k}: the gateway stopped with code {code}; end of its log:")
                print((part / "gateway.log").read_text(encoding="utf-8", errors="replace")[-3000:])
    finally:
        server.server.stop(0)
        recorder.close()
        for client, generate in originals:
            client.generate = generate
        _write_csv(out / "results.csv", rows, COLUMNS)
        _write_csv(out / "model_calls.csv", calls, ("mode", "images", "ok", "seconds"))
        summary = {**summarize(rows, ids, repeats, calls, steps), "minutes": minutes,
                   "wall_min": round((time.monotonic() - began) / 60, 1), "record_error": recorder.error}
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.make_archive(str(Path(work) / f"eval-{out.name}"), "zip", out)
    heldout = set(select("heldout"))
    for r in rows:
        if r["game_id"] not in heldout:            # held-out games are reported only through the mean
            print(f"{r['game_id']:<20}{r['normalized_score']:>8.4f}  raw {r['raw_best']}  steps {r['steps']}  "
                  f"speed {r['speed']}  {r['status']}")
    print(json.dumps(summary, indent=2))
    return summary
