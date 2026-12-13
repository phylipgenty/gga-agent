"""Protocol guardrails, frozen-screen unsticker, timeout guard, and exception -> skip wrapper."""
from __future__ import annotations

import json
import math
import queue
import threading
from dataclasses import dataclass
from typing import Any, Callable

from gga.protocol import (
    BUTTONS,
    MAX_HOLD_MS,
    MAX_KEYS,
    MAX_STEPS,
    NAMED_KEYS,
    Action,
    ToolSpec,
    normalize_key,
    valid_key,
    validate as gga_validate,
)

from .memory import EpisodeMemory

_SCROLL_FORBIDDEN_MODIFIERS = frozenset({"Control", "ControlLeft", "ControlRight", "Meta", "MetaLeft", "MetaRight"})


class ProtocolValidationError(ValueError):
    """Raised when an outgoing Action violates gga.protocol or relay rules."""


def _check_json_string_keys(value: Any, where: str) -> None:
    """Enforce JSON-only values and string-only dict keys (matching gga_inference_server)."""
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ProtocolValidationError(f"{where} contains non-finite float {value!r}")
        return
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ProtocolValidationError(f"{where} has non-string key {k!r}")
            _check_json_string_keys(v, f"{where}[{k!r}]")
        return
    if isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _check_json_string_keys(item, f"{where}[{i}]")
        return
    raise ProtocolValidationError(f"{where} has non-JSON value of type {type(value).__name__}")


def clamp_point(x: int | float, y: int | float, width: int, height: int) -> tuple[int, int]:
    """Clamp coordinates cleanly into [0, width-1] x [0, height-1]."""
    max_x = max(0, int(width) - 1)
    max_y = max(0, int(height) - 1)
    cx = max(0, min(max_x, int(round(x))))
    cy = max(0, min(max_y, int(round(y))))
    return cx, cy


def viewport_from_obs_or_tools(obs: Any, tools: list[ToolSpec] | None = None) -> tuple[int, int]:
    """Extract (width, height) from obs.info or fallback to the click tool schema."""
    info = getattr(obs, "info", None) or {}
    w = info.get("width")
    h = info.get("height")
    if isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0:
        return w, h
    if tools:
        for spec in tools:
            if spec.name == "click":
                props = spec.parameters.get("properties", {})
                max_x = props.get("x", {}).get("maximum")
                max_y = props.get("y", {}).get("maximum")
                if isinstance(max_x, int) and isinstance(max_y, int):
                    return max_x + 1, max_y + 1
    return 1600, 1000


def is_valid_key(name: str) -> bool:
    """Validate key against printable ASCII and gga.protocol.NAMED_KEYS."""
    if not isinstance(name, str) or not name:
        return False
    norm = normalize_key(name)
    return valid_key(name) and ((len(norm) == 1 and " " <= norm <= "~") or norm in NAMED_KEYS)


def validate_action(
    action: Any,
    width: int,
    height: int,
    *,
    held: dict[str, Any] | None = None,
    tools: list[ToolSpec] | None = None,
) -> Action:
    """Validate an Action against gga.protocol schemas, NAMED_KEYS, viewport bounds, and held limits.

    Returns a clean Action with normalized JSON-safe params/meta, or raises ProtocolValidationError.
    """
    if not isinstance(action, Action):
        raise ProtocolValidationError(f"Expected Action, got {type(action).__name__}")
    if not isinstance(action.tool, str) or not action.tool:
        raise ProtocolValidationError(f"Action.tool must be a non-empty string, got {action.tool!r}")
    if not isinstance(action.params, dict) or not isinstance(action.meta, dict):
        raise ProtocolValidationError("Action.params and Action.meta must be dicts")

    _check_json_string_keys(action.params, "Action.params")
    _check_json_string_keys(action.meta, "Action.meta")

    if tools is not None:
        allowed_tools = {t.name for t in tools}
        if action.tool not in allowed_tools:
            raise ProtocolValidationError(
                f"Tool {action.tool!r} is not in advertised tools ({', '.join(sorted(allowed_tools))})"
            )

    try:
        checked_params = gga_validate(action.tool, action.params, int(width), int(height))
    except Exception as exc:
        raise ProtocolValidationError(str(exc)) from exc

    # Dynamic held-state guards (catches refusals that static check cannot see)
    held_keys = set((held or {}).get("keys") or [])
    if action.tool == "scroll":
        if held_keys & _SCROLL_FORBIDDEN_MODIFIERS:
            raise ProtocolValidationError("scroll refused while Control or Meta is held")
        if int(checked_params.get("dx", 0)) == 0 and int(checked_params.get("dy", 0)) == 0:
            raise ProtocolValidationError("scroll requires non-zero dx or dy")
    elif action.tool in ("press_key", "key_down"):
        key = normalize_key(checked_params["key"])
        if not is_valid_key(key):
            raise ProtocolValidationError(f"Invalid key {key!r}")
        if key not in held_keys and len(held_keys) + 1 > MAX_KEYS:
            raise ProtocolValidationError(f"Holding {key!r} would exceed MAX_KEYS ({MAX_KEYS})")
    elif action.tool == "hold_keys":
        keys = {normalize_key(k) for k in checked_params["keys"]}
        for k in keys:
            if not is_valid_key(k):
                raise ProtocolValidationError(f"Invalid key {k!r}")
        if len(held_keys | keys) > MAX_KEYS:
            raise ProtocolValidationError(f"hold_keys would exceed MAX_KEYS ({MAX_KEYS})")
    elif action.tool == "sequence":
        steps = checked_params["steps"]
        if not 1 <= len(steps) <= MAX_STEPS:
            raise ProtocolValidationError(f"sequence must have 1..{MAX_STEPS} steps")
        for idx, step in enumerate(steps):
            for k in step.get("keys", []):
                if not is_valid_key(k):
                    raise ProtocolValidationError(f"sequence.steps[{idx}] invalid key {k!r}")
            for b in step.get("buttons", []):
                if b not in BUTTONS:
                    raise ProtocolValidationError(f"sequence.steps[{idx}] invalid button {b!r}")
            if "duration_ms" in step and not (0 <= int(step["duration_ms"]) <= MAX_HOLD_MS):
                raise ProtocolValidationError(f"sequence.steps[{idx}] duration_ms out of range")

    # Round-trip JSON check guarantees Hearth/gRPC relay serializability
    try:
        clean_params = json.loads(json.dumps(checked_params))
        clean_meta = json.loads(json.dumps(action.meta))
    except (TypeError, ValueError) as exc:
        raise ProtocolValidationError(f"Non-JSON-serializable action payload: {exc}") from exc

    return Action(tool=action.tool, params=clean_params, meta=clean_meta)


def safe_action(
    action: Any,
    width: int,
    height: int,
    *,
    held: dict[str, Any] | None = None,
    tools: list[ToolSpec] | None = None,
) -> Action:
    """Validate an Action, falling back cleanly to `skip` if validation fails."""
    try:
        return validate_action(action, width, height, held=held, tools=tools)
    except Exception as exc:
        return Action(
            tool="skip",
            params={},
            meta={"safety": "validation_fallback", "error": str(exc)[:200]},
        )


def run_with_timeout(
    fn: Callable[[], Action],
    timeout_s: float,
    *,
    meta_tag: str = "step",
) -> Action:
    """Execute `fn()` with a hard wall-clock timeout and exception -> skip wrapper.

    Guarantees Agent.step() never raises and never crosses the 90 s evaluation deadline.
    """
    result_q: queue.Queue[tuple[Action | None, BaseException | None]] = queue.Queue(maxsize=1)

    def _worker() -> None:
        try:
            result_q.put((fn(), None))
        except BaseException as exc:  # noqa: BLE001
            result_q.put((None, exc))

    thread = threading.Thread(target=_worker, name=f"gga-safety-{meta_tag}", daemon=True)
    thread.start()
    try:
        action, exc = result_q.get(timeout=max(0.001, float(timeout_s)))
    except queue.Empty:
        return Action(
            tool="skip",
            params={},
            meta={"safety": "timeout", "limit_s": round(float(timeout_s), 3)},
        )

    if exc is not None:
        return Action(
            tool="skip",
            params={},
            meta={
                "safety": "exception",
                "error_class": type(exc).__name__,
                "error": str(exc)[:200],
            },
        )
    if not isinstance(action, Action):
        return Action(
            tool="skip",
            params={},
            meta={"safety": "unusable_reply", "got": type(action).__name__},
        )
    return action


@dataclass
class SafetyConfig:
    decision_timeout_s: float = 80.0
    frozen_frame_limit: int = 12
    max_consecutive_refusals: int = 3
    max_restart_reopen_attempts: int = 2
    unsticker_keys: tuple[str, ...] = ("Space", "Enter", "r", "Escape")


class FrozenScreenUnsticker:
    """Generates safe recovery probes when the game appears stuck on a menu or death screen."""

    def __init__(self, config: SafetyConfig | None = None) -> None:
        self.config = config or SafetyConfig()

    def should_trigger(self, memory: EpisodeMemory) -> bool:
        return memory.frozen_streak >= self.config.frozen_frame_limit

    def next_action(
        self,
        memory: EpisodeMemory,
        width: int,
        height: int,
        *,
        button_candidates: list[tuple[int, int]] | None = None,
    ) -> Action:
        """Cycle through Coach menu click, discovered UI buttons, and safe recovery keys."""
        candidates: list[Action] = []

        # 1. Coach-identified menu/retry click first if available and not dead
        if memory.coach_menu_click is not None:
            cx, cy = clamp_point(memory.coach_menu_click[0], memory.coach_menu_click[1], width, height)
            if not memory.is_dead_click(cx, cy):
                candidates.append(Action("click", {"x": cx, "y": cy, "button": "left"}, {"safety": "unsticker"}))

        # 2. Discovered restart/start key from Coach or obs.info
        restart_key = memory.discovered_rules.get("restart_key")
        if isinstance(restart_key, str) and is_valid_key(restart_key) and not memory.is_dead_key(restart_key):
            candidates.append(Action("press_key", {"key": restart_key, "hold_ms": 100}, {"safety": "unsticker"}))

        # 3. Vision-detected high-contrast interior button candidates
        for bx, by in (button_candidates or ())[:3]:
            x, y = clamp_point(bx, by, width, height)
            if not memory.is_dead_click(x, y):
                candidates.append(Action("click", {"x": x, "y": y, "button": "left"}, {"safety": "unsticker"}))

        # 4. Standard unsticker keys
        for key in self.config.unsticker_keys:
            if is_valid_key(key) and not memory.is_dead_key(key):
                candidates.append(Action("press_key", {"key": key, "hold_ms": 100}, {"safety": "unsticker"}))

        # 5. Common Play / Retry button locations: center, lower-center, slightly above center
        for rx, ry in ((0.5, 0.5), (0.5, 0.62), (0.5, 0.38)):
            x, y = clamp_point(width * rx, height * ry, width, height)
            if not memory.is_dead_click(x, y):
                candidates.append(Action("click", {"x": x, "y": y, "button": "left"}, {"safety": "unsticker"}))

        if not candidates:
            x, y = clamp_point(width * 0.5, height * 0.5, width, height)
            return Action("click", {"x": x, "y": y, "button": "left"}, {"safety": "unsticker_fallback"})

        idx = memory.unsticker_index % len(candidates)
        memory.unsticker_index += 1
        action = candidates[idx]
        action.meta["unsticker_attempt"] = memory.unsticker_index
        action.meta["frozen_streak"] = memory.frozen_streak
        return action
