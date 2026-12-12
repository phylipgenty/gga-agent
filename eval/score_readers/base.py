"""Base interface and lightweight DOM/canvas score reader registry for local evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol


@dataclass(slots=True)
class ScoreReading:
    game_id: str
    value: float | None
    state: str = "playing"
    metric: str = "score"
    raw_text: str | None = None


class ScoreReader(Protocol):
    game_id: str
    metric: str

    def read_from_dom_js(self) -> str:
        """Return a JS expression evaluated in Playwright page.evaluate() yielding a dict."""
        ...

    def parse(self, payload: Any) -> ScoreReading:
        ...


class GenericTextScoreReader:
    """Default DOM text heuristic for unscored local browser games."""

    def __init__(self, game_id: str, metric: str = "score", selector: str = "body") -> None:
        self.game_id = game_id
        self.metric = metric
        self.selector = selector

    def read_from_dom_js(self) -> str:
        return (
            "() => {"
            f" const el = document.querySelector({self.selector!r});"
            " return { text: el ? (el.innerText || '').slice(0, 500) : '' };"
            "}"
        )

    def parse(self, payload: Any) -> ScoreReading:
        import re

        text = payload.get("text", "") if isinstance(payload, dict) else ""
        match = re.search(r"(?:score|dollars|\$|points)\s*[:=]?\s*(-?\d+(?:\.\d+)?)", text, re.IGNORECASE)
        val = float(match.group(1)) if match else None
        return ScoreReading(
            game_id=self.game_id,
            value=val,
            state="playing" if text else "unavailable",
            metric=self.metric,
            raw_text=text[:120] if text else None,
        )


REGISTRY: dict[str, ScoreReader] = {}


def register_reader(reader: ScoreReader) -> ScoreReader:
    REGISTRY[reader.game_id] = reader
    return reader


def get_reader(game_id: str) -> ScoreReader:
    return REGISTRY.get(game_id) or GenericTextScoreReader(game_id=game_id)


# Register default generic readers for the 4 published public games
for _gid, _metric in (
    ("off_line", "score"),
    ("blarglike", "score"),
    ("asteroid_capitalist", "dollars"),
    ("cavebots", "survival_seconds"),
):
    register_reader(GenericTextScoreReader(game_id=_gid, metric=_metric))
