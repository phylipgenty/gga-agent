"""Episode boundary detection and real-time vs turn-based mode routing."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

RESTART_DROP_CODES = frozenset({"reload", "relaunch"})

_TURN_BASED_KEYWORDS = (
    "turn-based",
    "turn based",
    "one grid step per press",
    "grid step",
    "roguelike",
    "puzzle",
    "chess",
    "board game",
    "card game",
    "each move",
    "every move",
)

_REAL_TIME_KEYWORDS = (
    "real-time",
    "real time",
    "steer",
    "fly",
    "dodge",
    "hold the left mouse button",
    "fire continuously",
    "survive",
    "racing",
    "action",
    "shooter",
    "platformer",
)


class TransitionKind(str, Enum):
    NONE = "none"
    NEW_GAME = "new_game"
    GAME_RESTART = "game_restart"


class GameMode(str, Enum):
    REAL_TIME = "real_time"
    TURN_BASED = "turn_based"


@dataclass(slots=True)
class RouteDecision:
    transition: TransitionKind
    mode: GameMode
    restart_reason: str | None = None


class Router:
    """Detects episode resets/restarts and routes between real-time and turn-based play."""

    def __init__(self) -> None:
        self.last_elapsed_s: float | None = None
        self.current_mode: GameMode = GameMode.REAL_TIME

    def detect_transition(self, obs: Any) -> tuple[TransitionKind, str | None]:
        """Detect a new game boundary or in-episode reload/relaunch.

        Per gga.protocol.Agent contract:
        - obs.elapsed_s dropping below previous elapsed_s -> new game.
        - obs.elapsed_s == previous elapsed_s with empty last_action -> previous
          game ended at its first observation and a new game started at the same t.
        - obs.last_action["dropped"] containing code 'reload' or 'relaunch' ->
          same game restarted from its start while elapsed_s keeps increasing.
        """
        elapsed_s = float(getattr(obs, "elapsed_s", 0.0))
        last_action = getattr(obs, "last_action", None) or {}

        if self.last_elapsed_s is None:
            return TransitionKind.NEW_GAME, "first_observation"

        if elapsed_s < self.last_elapsed_s:
            return TransitionKind.NEW_GAME, f"elapsed_reset({self.last_elapsed_s:.2f}->{elapsed_s:.2f})"

        if elapsed_s == self.last_elapsed_s and not last_action:
            return TransitionKind.NEW_GAME, f"same_elapsed_empty_last_action({elapsed_s:.2f})"

        for dropped in last_action.get("dropped") or ():
            code = dropped.get("code") if isinstance(dropped, dict) else None
            if code in RESTART_DROP_CODES:
                return TransitionKind.GAME_RESTART, str(code)

        return TransitionKind.NONE, None

    def classify_mode(self, obs: Any, intra_step_diff: float | None = None) -> GameMode:
        """Infer whether the active game is turn-based or real-time."""
        info = getattr(obs, "info", None) or {}
        text = " ".join(
            str(info.get(k, "") or "") for k in ("description", "controls", "genre", "title")
        ).lower()

        turn_hits = sum(1 for kw in _TURN_BASED_KEYWORDS if kw in text)
        rt_hits = sum(1 for kw in _REAL_TIME_KEYWORDS if kw in text)

        if turn_hits > rt_hits:
            self.current_mode = GameMode.TURN_BASED
            return self.current_mode
        if rt_hits > turn_hits:
            self.current_mode = GameMode.REAL_TIME
            return self.current_mode

        # Heuristic fallback: if frames change within a single grid interval with no input, real-time
        if intra_step_diff is not None and intra_step_diff > 2.5:
            self.current_mode = GameMode.REAL_TIME
        return self.current_mode

    def route(self, obs: Any, intra_step_diff: float | None = None) -> RouteDecision:
        """Detect transition, update last_elapsed_s, and return routing decision."""
        transition, reason = self.detect_transition(obs)
        if transition == TransitionKind.NEW_GAME:
            self.current_mode = GameMode.REAL_TIME
        mode = self.classify_mode(obs, intra_step_diff=intra_step_diff)
        self.last_elapsed_s = float(getattr(obs, "elapsed_s", 0.0))
        return RouteDecision(transition=transition, mode=mode, restart_reason=reason)
