"""Per-game episodic memory, failure notes, and dead-action blacklists."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ActionRecord:
    """Compact summary of a decision and its observed outcome (never stores JPEGs)."""
    step: int
    elapsed_s: float
    tool: str
    params: dict[str, Any]
    ok: bool = True
    error: str | None = None
    frame_diff: float = 0.0


@dataclass
class EpisodeMemory:
    """Episodic state wiped cleanly at every new game boundary."""
    episode_id: int = 0
    step_count: int = 0
    restarts: int = 0
    game_mode: str = "real_time"
    last_elapsed_s: float | None = None
    opened: bool = False
    opener_index: int = 0

    frozen_streak: int = 0
    unsticker_index: int = 0
    consecutive_refusals: int = 0
    total_refusals: int = 0
    total_skips: int = 0
    total_drops: int = 0

    last_sent_tool: str | None = None
    last_sent_params: dict[str, Any] = field(default_factory=dict)
    recent_actions: deque[ActionRecord] = field(default_factory=lambda: deque(maxlen=64))
    post_death_notes: list[str] = field(default_factory=list)
    coach_notes: list[str] = field(default_factory=list)
    discovered_rules: dict[str, Any] = field(default_factory=dict)

    # Dead actions that were refused or repeatedly produced zero screen change
    dead_keys: set[str] = field(default_factory=set)
    dead_clicks: set[tuple[int, int]] = field(default_factory=set)
    _ineffective_key_counts: dict[str, int] = field(default_factory=dict)
    _ineffective_click_counts: dict[tuple[int, int], int] = field(default_factory=dict)
    refused_log: list[dict[str, Any]] = field(default_factory=list)

    def reset(self, new_episode_id: int | None = None) -> None:
        """Wipe all per-game episodic state on episode boundary."""
        self.episode_id = (self.episode_id + 1) if new_episode_id is None else new_episode_id
        self.step_count = 0
        self.restarts = 0
        self.game_mode = "real_time"
        self.last_elapsed_s = None
        self.opened = False
        self.opener_index = 0

        self.frozen_streak = 0
        self.unsticker_index = 0
        self.consecutive_refusals = 0
        self.total_refusals = 0
        self.total_skips = 0
        self.total_drops = 0

        self.last_sent_tool = None
        self.last_sent_params = {}
        self.recent_actions.clear()
        self.post_death_notes.clear()
        self.coach_notes.clear()
        self.discovered_rules.clear()

        self.dead_keys.clear()
        self.dead_clicks.clear()
        self._ineffective_key_counts.clear()
        self._ineffective_click_counts.clear()
        self.refused_log.clear()

    def soft_restart(self, reason: str, max_restarts: int = 2) -> bool:
        """Handle in-episode reload/relaunch by re-arming the opener (bounded)."""
        self.add_death_note(f"in-episode restart ({reason}) at step {self.step_count}")
        if self.restarts >= max_restarts:
            return False
        self.restarts += 1
        self.opened = False
        self.opener_index = 0
        self.frozen_streak = 0
        return True

    def add_death_note(self, note: str, max_notes: int = 20) -> None:
        """Record a concise post-death or restart diagnostic note."""
        self.post_death_notes.append(note)
        if len(self.post_death_notes) > max_notes:
            del self.post_death_notes[:-max_notes]

    def add_coach_note(self, note: str, max_notes: int = 20) -> None:
        """Record a concise planner/coach insight."""
        if note and (not self.coach_notes or self.coach_notes[-1] != note):
            self.coach_notes.append(note)
            if len(self.coach_notes) > max_notes:
                del self.coach_notes[:-max_notes]

    @staticmethod
    def _click_bucket(x: int, y: int, bucket_px: int = 16) -> tuple[int, int]:
        return (int(x) // bucket_px, int(y) // bucket_px)

    def mark_dead_key(self, key: str) -> None:
        if key:
            self.dead_keys.add(str(key))

    def mark_dead_click(self, x: int, y: int) -> None:
        self.dead_clicks.add(self._click_bucket(x, y))

    def is_dead_key(self, key: str) -> bool:
        return str(key) in self.dead_keys

    def is_dead_click(self, x: int, y: int) -> bool:
        return self._click_bucket(x, y) in self.dead_clicks

    def record_outcome(
        self,
        last_action: dict[str, Any] | None,
        frame_diff: float,
        diff_threshold: float = 1.5,
        ineffective_limit: int = 4,
    ) -> None:
        """Ingest feedback from obs.last_action and update refusal/dead-action state."""
        if not last_action:
            return

        dropped = last_action.get("dropped") or []
        if dropped:
            self.total_drops += len(dropped)

        # Harness-substituted skip (e.g. local timeout/exception notice) was not our action.
        if last_action.get("notice"):
            self.add_death_note(f"harness notice: {last_action['notice']}")
            return

        ok = last_action.get("ok", True)
        tool = str(last_action.get("tool", self.last_sent_tool or ""))
        error = last_action.get("error")

        if ok is False:
            self.consecutive_refusals += 1
            self.total_refusals += 1
            self.refused_log.append(
                {
                    "step": self.step_count,
                    "tool": tool,
                    "error": error,
                    "params": dict(self.last_sent_params),
                }
            )
            if len(self.refused_log) > 32:
                del self.refused_log[:-32]
            if self.last_sent_tool == "press_key" and "key" in self.last_sent_params:
                self.mark_dead_key(str(self.last_sent_params["key"]))
            elif self.last_sent_tool == "click" and "x" in self.last_sent_params and "y" in self.last_sent_params:
                self.mark_dead_click(int(self.last_sent_params["x"]), int(self.last_sent_params["y"]))
        else:
            self.consecutive_refusals = 0
            # Track actions that repeatedly yield zero visual change
            if tool != "skip" and frame_diff < diff_threshold:
                if self.last_sent_tool == "press_key" and "key" in self.last_sent_params:
                    k = str(self.last_sent_params["key"])
                    self._ineffective_key_counts[k] = self._ineffective_key_counts.get(k, 0) + 1
                    if self._ineffective_key_counts[k] >= ineffective_limit:
                        self.mark_dead_key(k)
                elif self.last_sent_tool == "click" and "x" in self.last_sent_params and "y" in self.last_sent_params:
                    bucket = self._click_bucket(int(self.last_sent_params["x"]), int(self.last_sent_params["y"]))
                    self._ineffective_click_counts[bucket] = self._ineffective_click_counts.get(bucket, 0) + 1
                    if self._ineffective_click_counts[bucket] >= ineffective_limit:
                        self.dead_clicks.add(bucket)
            elif frame_diff >= diff_threshold:
                # Reset ineffective counts when something clearly moved the screen
                if self.last_sent_tool == "press_key" and "key" in self.last_sent_params:
                    self._ineffective_key_counts.pop(str(self.last_sent_params["key"]), None)
                elif self.last_sent_tool == "click" and "x" in self.last_sent_params and "y" in self.last_sent_params:
                    bucket = self._click_bucket(int(self.last_sent_params["x"]), int(self.last_sent_params["y"]))
                    self._ineffective_click_counts.pop(bucket, None)

        if self.recent_actions:
            self.recent_actions[-1].ok = bool(ok)
            self.recent_actions[-1].error = str(error) if error is not None else None
            self.recent_actions[-1].frame_diff = float(frame_diff)

    def record_sent(self, elapsed_s: float, tool: str, params: dict[str, Any]) -> None:
        """Record an outgoing action (compact, JSON-safe)."""
        self.last_sent_tool = tool
        self.last_sent_params = dict(params)
        if tool == "skip":
            self.total_skips += 1
        self.recent_actions.append(
            ActionRecord(
                step=self.step_count,
                elapsed_s=elapsed_s,
                tool=tool,
                params=dict(params),
            )
        )

    def summary(self) -> dict[str, Any]:
        """Lightweight JSON-serializable state snapshot for Coach / logging."""
        return {
            "episode_id": self.episode_id,
            "step_count": self.step_count,
            "restarts": self.restarts,
            "game_mode": self.game_mode,
            "frozen_streak": self.frozen_streak,
            "total_refusals": self.total_refusals,
            "total_skips": self.total_skips,
            "dead_keys": sorted(self.dead_keys),
            "dead_clicks_count": len(self.dead_clicks),
            "post_death_notes": list(self.post_death_notes[-5:]),
            "coach_notes": list(self.coach_notes[-5:]),
        }
