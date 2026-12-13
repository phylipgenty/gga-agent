"""Fast action generator (~200-250ms cadence): openers, probing, structured VLM, and macros."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from gga.protocol import Action, ToolSpec, normalize_key

from .coach import Coach
from .memory import EpisodeMemory
from .perception import Perception, PerceptionResult
from .router import GameMode
from .safety import clamp_point, is_valid_key
from .server_client import LocalLLMClient


@dataclass
class ActorConfig:
    target_step_ms: float = 200.0
    active_program_skip_threshold_s: float = 0.15
    default_sequence_duration_ms: int = 400
    turn_based_tap_hold_ms: int = 100


def parse_vlm_action(raw_text: str, width: int, height: int) -> Action | None:
    """Robustly parse a JSON Action from VLM text, clamping coordinates and normalizing keys."""
    if not raw_text:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE | re.DOTALL)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("tool"), str):
        return None
    tool = parsed["tool"].strip()
    raw_params = parsed.get("params")
    params: dict[str, Any] = dict(raw_params) if isinstance(raw_params, dict) else {}

    # Clamp pointer coordinates proactively so minor VLM rounding slips never get refused
    if "x" in params and "y" in params:
        try:
            cx, cy = clamp_point(float(params["x"]), float(params["y"]), width, height)
            params["x"], params["y"] = cx, cy
        except (TypeError, ValueError):
            pass
    if "x2" in params and "y2" in params:
        try:
            cx2, cy2 = clamp_point(float(params["x2"]), float(params["y2"]), width, height)
            params["x2"], params["y2"] = cx2, cy2
        except (TypeError, ValueError):
            pass

    if "key" in params and isinstance(params["key"], str):
        params["key"] = normalize_key(params["key"])
    if "keys" in params and isinstance(params["keys"], list):
        params["keys"] = [normalize_key(str(k)) for k in params["keys"] if isinstance(k, str)]
    if tool == "sequence" and isinstance(params.get("steps"), list):
        fixed_steps: list[dict[str, Any]] = []
        for step in params["steps"]:
            if not isinstance(step, dict):
                continue
            s = dict(step)
            if "x" in s and "y" in s:
                try:
                    s["x"], s["y"] = clamp_point(float(s["x"]), float(s["y"]), width, height)
                except (TypeError, ValueError):
                    s.pop("x", None)
                    s.pop("y", None)
            if isinstance(s.get("keys"), list):
                s["keys"] = [normalize_key(str(k)) for k in s["keys"] if isinstance(k, str)]
            if "duration_ms" not in s and "duration_frames" not in s:
                s["duration_ms"] = 200
            fixed_steps.append(s)
        params["steps"] = fixed_steps

    return Action(tool=tool, params=params, meta={"source": "llm"})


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

    def _opening_action(
        self,
        memory: EpisodeMemory,
        perception: PerceptionResult,
        width: int,
        height: int,
    ) -> Action | None:
        """Execute discovered start-screen openers once per episode/restart."""
        if memory.opened:
            return None

        # If Coach explicitly identified a menu click, use it immediately
        if memory.coach_menu_click is not None:
            cx, cy = clamp_point(memory.coach_menu_click[0], memory.coach_menu_click[1], width, height)
            if not memory.is_dead_click(cx, cy):
                memory.opened = True
                return Action("click", {"x": cx, "y": cy, "button": "left"}, {"phase": "opening_coach"})

        openers = memory.discovered_rules.get("openers") or [
            {"tool": "press_key", "key": "Space"},
            {"tool": "press_key", "key": "Enter"},
            {"tool": "click_button"},
        ]
        if memory.opener_index >= len(openers):
            memory.opened = True
            return None

        spec = openers[memory.opener_index]
        memory.opener_index += 1
        if memory.opener_index >= len(openers):
            memory.opened = True

        if spec.get("tool") in ("click_center", "click_button"):
            # Prefer a non-dead vision-detected interior button candidate, else viewport center
            target = (width // 2, height // 2)
            for bx, by in perception.button_candidates:
                cx, cy = clamp_point(bx, by, width, height)
                if not memory.is_dead_click(cx, cy):
                    target = (cx, cy)
                    break
            return Action("click", {"x": target[0], "y": target[1], "button": "left"}, {"phase": "opening"})

        key = str(spec.get("key", "Space"))
        if not is_valid_key(key) or memory.is_dead_key(key):
            key = "Space"
        return Action("press_key", {"key": key, "hold_ms": 100}, {"phase": "opening"})

    def _try_llm_action(
        self,
        obs: Any,
        memory: EpisodeMemory,
        perception: PerceptionResult,
        width: int,
        height: int,
    ) -> Action | None:
        """Optional localhost VLM decision using grid-annotated frame and concise telemetry."""
        if self.client is None or not self.client.enabled:
            return None
        info = getattr(obs, "info", None) or {}
        raw_img = getattr(obs, "image", b"") or b""
        annotated = Perception.annotate_grid_jpeg(raw_img, width, height) if raw_img else None
        telemetry = {
            "viewport": [width, height],
            "mode": memory.game_mode,
            "step": memory.step_count,
            "motion_centroid": perception.motion_centroid,
            "motion_vector": perception.motion_vector,
            "ui_changed": perception.ui_changed,
            "coach_phase": memory.coach_phase,
            "coach_strategy": memory.coach_strategy,
            "dead_keys": sorted(memory.dead_keys),
            "action_effects": {k: v.to_dict() for k, v in list(memory.action_effects.items())[:6]},
        }
        prompt = (
            f"Controls: {info.get('controls', '')}\n"
            f"Telemetry: {json.dumps(telemetry)}\n"
            "Output ONLY one JSON object: {\"tool\": \"...\", \"params\": {...}}.\n"
            "Use `sequence` for real-time continuous moves, `press_key` for turn-based taps, "
            "`click` for buttons/targets."
        )
        messages = self.client.build_messages(
            system_prompt="You are a fast game-playing agent. Output strict JSON only, no explanation.",
            user_prompt=prompt,
            image_jpeg=annotated,
        )
        raw = self.client.chat_completion_sync(messages, timeout_s=2.0)
        if not raw:
            return None
        return parse_vlm_action(raw, width, height)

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
        """Select the next action: opener -> menu recovery -> controller -> VLM -> prober/policy."""
        # 1. Start-screen opener
        opener = self._opening_action(memory, perception, width, height)
        if opener is not None:
            return opener

        # 2. Coach-directed menu/death recovery click if Coach spotted a Play/Retry/OK button
        if memory.coach_phase in ("menu", "dead") and memory.coach_menu_click is not None:
            cx, cy = clamp_point(memory.coach_menu_click[0], memory.coach_menu_click[1], width, height)
            if not memory.is_dead_click(cx, cy):
                memory.coach_menu_click = None
                return Action("click", {"x": cx, "y": cy, "button": "left"}, {"source": "coach_menu_click"})

        # 3. Sandboxed Coach controller (if one has been compiled and installed)
        ctrl_state = {
            "step": memory.step_count,
            "elapsed_s": float(getattr(obs, "elapsed_s", 0.0)),
            "width": width,
            "height": height,
            "mode": mode.value,
            "frame_diff": perception.frame_diff,
            "intra_step_diff": perception.intra_step_diff,
            "ui_changed": perception.ui_changed,
            "scene_changed": perception.scene_changed,
            "active_area_ratio": perception.active_area_ratio,
            "motion_centroid": perception.motion_centroid,
            "motion_vector": perception.motion_vector,
            "motion_bbox": perception.motion_bbox,
            "button_candidates": list(perception.button_candidates),
            "mean_luma": perception.mean_luma,
            "dead_keys": sorted(memory.dead_keys),
            "action_effects": {k: v.to_dict() for k, v in memory.action_effects.items()},
        }
        ctrl_action = coach.query_controller(ctrl_state)
        if ctrl_action is not None:
            return ctrl_action

        # 4. Optional localhost VLM server
        llm_action = self._try_llm_action(obs, memory, perception, width, height)
        if llm_action is not None:
            return llm_action

        # 5. Empirical control prober -> verified effective keys -> fast mode-aware policy
        raw_keys = memory.discovered_rules.get("movement_keys") or [
            "ArrowRight",
            "ArrowUp",
            "ArrowDown",
            "ArrowLeft",
        ]
        candidate_keys = [k for k in raw_keys if is_valid_key(k) and not memory.is_dead_key(k)]
        if not candidate_keys:
            candidate_keys = ["ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown"]

        unprobed = memory.unprobed_keys(candidate_keys)
        if unprobed:
            key = unprobed[0]
            source = "control_prober"
        else:
            ranked = memory.effective_keys(candidate_keys) or candidate_keys
            key = ranked[memory.step_count % len(ranked)]
            source = "actor_turn" if mode == GameMode.TURN_BASED else "actor_sequence"

        if mode == GameMode.TURN_BASED:
            return Action(
                tool="press_key",
                params={"key": key, "hold_ms": self.config.turn_based_tap_hold_ms},
                meta={"mode": mode.value, "source": source},
            )

        # Real-time mode: emit a timed sequence macro so the game moves smoothly while thinking
        dur_ms = int(self.config.default_sequence_duration_ms)
        step_payload: dict[str, Any] = {"keys": [key], "duration_ms": dur_ms}
        if memory.discovered_rules.get("uses_mouse_aim"):
            if perception.motion_centroid is not None:
                tx, ty = clamp_point(perception.motion_centroid[0], perception.motion_centroid[1], width, height)
            else:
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
            meta={"mode": mode.value, "source": source, "duration_ms": dur_ms},
        )
