"""Fast action generator (~200-250ms cadence) emitting `sequence` macros and fast `skip`."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from gga.protocol import Action, ToolSpec

from .coach import Coach
from .memory import EpisodeMemory
from .perception import PerceptionResult
from .router import GameMode
from .safety import clamp_point, is_valid_key
from .server_client import LocalLLMClient


@dataclass
class ActorConfig:
    target_step_ms: float = 200.0
    active_program_skip_threshold_s: float = 0.15
    default_sequence_duration_ms: int = 400
    turn_based_tap_hold_ms: int = 100


class Actor:
    """Generates low-latency actions tailored to real-time vs turn-based games."""

    def __init__(
        self,
        config: ActorConfig | None = None,
        client: LocalLLMClient | None = None,
    ) -> None:
        self.config = config or ActorConfig()
        self.client = client

    def should_fast_skip(self, obs: Any, memory: EpisodeMemory) -> bool:
        """True when a running sequence macro still has enough time remaining.

        Returning `skip` immediately in <5 ms avoids cancelling an active move or hold.
        """
        if not memory.opened:
            return False
        program_left_s = float(getattr(obs, "program_left_s", 0.0) or 0.0)
        if program_left_s <= self.config.active_program_skip_threshold_s:
            return False
        last_action = getattr(obs, "last_action", None) or {}
        if last_action.get("ok") is False or last_action.get("dropped"):
            return False
        return True

    def _opening_action(self, memory: EpisodeMemory, width: int, height: int) -> Action | None:
        """Execute discovered start-screen openers once per episode/restart."""
        if memory.opened:
            return None
        openers = memory.discovered_rules.get("openers") or [
            {"tool": "press_key", "key": "Space"},
            {"tool": "press_key", "key": "Enter"},
            {"tool": "click_center"},
        ]
        if memory.opener_index >= len(openers):
            memory.opened = True
            return None

        spec = openers[memory.opener_index]
        memory.opener_index += 1
        if memory.opener_index >= len(openers):
            memory.opened = True

        if spec.get("tool") == "click_center":
            x, y = clamp_point(width * 0.5, height * 0.5, width, height)
            return Action("click", {"x": x, "y": y, "button": "left"}, {"phase": "opening"})

        key = str(spec.get("key", "Space"))
        if not is_valid_key(key) or memory.is_dead_key(key):
            key = "Space"
        return Action("press_key", {"key": key, "hold_ms": 100}, {"phase": "opening"})

    def _try_llm_action(
        self,
        obs: Any,
        memory: EpisodeMemory,
        width: int,
        height: int,
    ) -> Action | None:
        """Optional localhost VLM decision when server is enabled."""
        if self.client is None or not self.client.enabled:
            return None
        info = getattr(obs, "info", None) or {}
        prompt = (
            f"Viewport: {width}x{height}. Mode: {memory.game_mode}. "
            f"Controls: {info.get('controls', '')}\n"
            f"Coach notes: {memory.coach_notes[-2:]}\n"
            'Respond ONLY with JSON: {"tool": "<name>", "params": {...}}'
        )
        messages = self.client.build_messages(
            system_prompt="You are a fast game-playing agent. Output strict JSON only.",
            user_prompt=prompt,
            image_jpeg=getattr(obs, "image", None),
        )
        raw = self.client.chat_completion_sync(messages, timeout_s=2.0)
        if not raw:
            return None
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, dict) and isinstance(parsed.get("tool"), str) and isinstance(parsed.get("params"), dict):
            return Action(parsed["tool"], parsed["params"], {"source": "llm"})
        return None

    def act(
        self,
        obs: Any,
        tools: list[ToolSpec],
        memory: EpisodeMemory,
        perception: PerceptionResult,
        mode: GameMode,
        coach: Coach,
        width: int,
        height: int,
    ) -> Action:
        """Select the next action using opening -> controller -> optional VLM -> fast heuristic."""
        # 1. Start-screen opener
        opener = self._opening_action(memory, width, height)
        if opener is not None:
            return opener

        # 2. Sandboxed Coach controller (if one has been compiled and installed)
        ctrl_state = {
            "step": memory.step_count,
            "elapsed_s": float(getattr(obs, "elapsed_s", 0.0)),
            "width": width,
            "height": height,
            "mode": mode.value,
            "frame_diff": perception.frame_diff,
            "ui_changed": perception.ui_changed,
            "mean_luma": perception.mean_luma,
            "dead_keys": sorted(memory.dead_keys),
        }
        ctrl_action = coach.query_controller(ctrl_state)
        if ctrl_action is not None:
            return ctrl_action

        # 3. Optional localhost VLM server
        llm_action = self._try_llm_action(obs, memory, width, height)
        if llm_action is not None:
            return llm_action

        # 4. Fast deterministic policy (turn-based discrete taps vs real-time sequence macros)
        raw_keys = memory.discovered_rules.get("movement_keys") or [
            "ArrowRight",
            "ArrowUp",
            "ArrowDown",
            "ArrowLeft",
        ]
        candidate_keys = [k for k in raw_keys if is_valid_key(k) and not memory.is_dead_key(k)]
        if not candidate_keys:
            candidate_keys = ["ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown"]

        key = candidate_keys[memory.step_count % len(candidate_keys)]

        if mode == GameMode.TURN_BASED:
            return Action(
                tool="press_key",
                params={"key": key, "hold_ms": self.config.turn_based_tap_hold_ms},
                meta={"mode": mode.value, "source": "actor_turn"},
            )

        # Real-time mode: emit a timed sequence macro so the game moves smoothly while thinking
        dur_ms = int(self.config.default_sequence_duration_ms)
        step_payload: dict[str, Any] = {"keys": [key], "duration_ms": dur_ms}
        if memory.discovered_rules.get("uses_mouse_aim"):
            tx, ty = clamp_point(width * 0.65, height * 0.5, width, height)
            step_payload["x"] = tx
            step_payload["y"] = ty
            step_payload["buttons"] = ["left"]

        return Action(
            tool="sequence",
            params={
                "steps": [
                    step_payload,
                    {"keys": [], "buttons": [], "duration_ms": 0},
                ]
            },
            meta={"mode": mode.value, "source": "actor_sequence", "duration_ms": dur_ms},
        )
