"""Keeps what the agent did, to see why a game went badly: a line per action, and a small screenshot now and then.

<out>/<game>-<n>.jsonl holds the actions of the n-th start of that game, <out>/<game>-<n>/ its screenshots,
named by game second. A field that did not change since the line before is left out. Held-out games are never recorded.
"""
from __future__ import annotations

import io
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SHOT_EVERY_S = 10.0
SHOT_WIDTH = 480


def _save_shot(jpeg: bytes, path: Path) -> None:
    from PIL import Image
    image = Image.open(io.BytesIO(jpeg)).convert("RGB")
    image.thumbnail((SHOT_WIDTH, SHOT_WIDTH))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=60)


class Recorder:
    def __init__(self, out: Path, games: dict[str, str], probe=None) -> None:
        """games: brief -> game id of the games to record. probe(agent): a dict of the agent's own notes."""
        self.out, self.games, self.probe = Path(out), games, probe
        self.starts: Counter = Counter()
        self.last_t, self.name, self.next_shot, self.seen = float("inf"), None, 0.0, {}
        self.pool = ThreadPoolExecutor(1)          # files are written off the agent's clock
        self.error: str | None = None
        self.out.mkdir(parents=True, exist_ok=True)

    def wrap(self, agent) -> None:
        original = agent.step

        def recorded(obs, tools):
            started = time.perf_counter()
            action = original(obs, tools)
            seconds = time.perf_counter() - started
            try:
                self._record(agent, obs, action, seconds)
            except Exception as exc:               # recording must never change how the agent plays
                self.error = self.error or repr(exc)
            return action

        agent.step = recorded

    def _record(self, agent, obs, action, seconds: float) -> None:
        if obs.elapsed_s < self.last_t:
            game = self.games.get((obs.info or {}).get("description"))
            self.name = f"{game}-{self.starts[game]}" if game else None
            self.starts[game] += 1
            self.next_shot, self.seen = 0.0, {}
        self.last_t = obs.elapsed_s
        if self.name is None:
            return
        line = {"t": round(obs.elapsed_s, 2), "s": round(seconds, 3), "tool": action.tool, "params": action.params}
        if (obs.last_action or {}).get("ok") is False:
            line["refused"] = obs.last_action.get("error")
        for key, value in (self.probe(agent) if self.probe else {}).items():
            if self.seen.get(key) != value:
                self.seen[key] = line[key] = value
        text = json.dumps(line, default=str) + "\n"
        self.pool.submit(self._guard, self._append, self.out / f"{self.name}.jsonl", text)
        if obs.elapsed_s >= self.next_shot:
            self.next_shot = obs.elapsed_s + SHOT_EVERY_S
            self.pool.submit(self._guard, _save_shot, obs.image, self.out / self.name / f"{int(obs.elapsed_s):04d}.jpg")

    @staticmethod
    def _append(path: Path, text: str) -> None:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(text)

    def _guard(self, fn, *args) -> None:
        try:
            fn(*args)
        except Exception as exc:
            self.error = self.error or repr(exc)

    def close(self) -> None:
        self.pool.shutdown(wait=True)
