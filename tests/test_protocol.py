"""Protocol validation tests against gga.protocol.NAMED_KEYS, schemas, and viewport bounds."""
from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from gga.agent_worker import load_agent
from gga.protocol import (
    MAX_KEYS,
    NAMED_KEYS,
    Action,
    Observation,
    tools as gga_tools,
    validate as gga_validate,
)
from gga_team.agent import Agent
from gga_team.safety import ProtocolValidationError, is_valid_key, safe_action, validate_action


def _make_jpeg(width: int = 64, height: int = 64, color: tuple[int, int, int] = (20, 40, 80)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def _make_obs(
    *,
    width: int = 640,
    height: int = 640,
    elapsed_s: float = 0.2,
    description: str = "Stay on the green line.",
    controls: str = "Press Space to start; use arrow keys to steer.",
    program_left_s: float = 0.0,
    last_action: dict | None = None,
    color: tuple[int, int, int] = (20, 40, 80),
) -> Observation:
    img = _make_jpeg(64, 64, color)
    return Observation(
        image=img,
        elapsed_s=elapsed_s,
        info={
            "description": description,
            "controls": controls,
            "width": width,
            "height": height,
            "remaining_s": max(0.0, 60.0 - elapsed_s),
            "fps": 20,
            "grid_frames": 4,
            "watchdog_frames": 200,
            "max_keys": MAX_KEYS,
            "max_steps": 200,
        },
        frames=[(elapsed_s, img)],
        held={"keys": [], "buttons": [], "pointer": None},
        program_left_s=program_left_s,
        last_action=last_action or {},
        frame=max(4, round(elapsed_s * 20)),
    )


def test_all_named_keys_and_printable_ascii_accepted() -> None:
    for key in NAMED_KEYS:
        assert is_valid_key(key), f"NAMED_KEY {key!r} should be accepted"
    for ch in ("a", "z", "0", "9", "/", " "):
        assert is_valid_key(ch)
    for bad in ("", "NotARealKey", "ArrowDiagonal", "Ctrl+Shift"):
        assert not is_valid_key(bad)


def test_viewport_bounds_enforced_for_pointer_tools() -> None:
    w, h = 640, 480
    specs = gga_tools(w, h)

    # Valid boundary corners
    valid_click = validate_action(Action("click", {"x": 0, "y": 0}), w, h, tools=specs)
    assert valid_click.params == {"x": 0, "y": 0}
    validate_action(Action("click", {"x": w - 1, "y": h - 1}), w, h, tools=specs)

    # Out-of-bounds coordinates rejected
    for bad_x, bad_y in ((-1, 10), (w, 10), (10, -1), (10, h)):
        with pytest.raises(ProtocolValidationError):
            validate_action(Action("click", {"x": bad_x, "y": bad_y}), w, h, tools=specs)

    # Sequence step with x without y rejected
    with pytest.raises(ProtocolValidationError):
        validate_action(
            Action("sequence", {"steps": [{"x": 100, "duration_ms": 100}]}),
            w,
            h,
            tools=specs,
        )


def test_unknown_tool_bad_key_and_non_string_keys_rejected() -> None:
    w, h = 800, 600
    specs = gga_tools(w, h)

    with pytest.raises(ProtocolValidationError):
        validate_action(Action("teleport", {"x": 10, "y": 10}), w, h, tools=specs)

    with pytest.raises(ProtocolValidationError):
        validate_action(Action("press_key", {"key": "JumpKey"}), w, h, tools=specs)

    with pytest.raises(ProtocolValidationError):
        validate_action(Action("skip", {}, {1: "non_string_meta_key"}), w, h, tools=specs)  # type: ignore[dict-item]

    # Scroll refused while Control or Meta is held
    with pytest.raises(ProtocolValidationError):
        validate_action(
            Action("scroll", {"x": 100, "y": 100, "dy": 100}),
            w,
            h,
            held={"keys": ["Control"], "buttons": [], "pointer": [100, 100]},
            tools=specs,
        )

    # Holding more than MAX_KEYS refused
    already_held = ["a", "b", "c", "d", "e", "f", "g", "h"]
    assert len(already_held) == MAX_KEYS
    with pytest.raises(ProtocolValidationError):
        validate_action(
            Action("press_key", {"key": "i"}),
            w,
            h,
            held={"keys": already_held, "buttons": [], "pointer": None},
            tools=specs,
        )


def test_safe_action_degrades_invalid_action_to_skip() -> None:
    w, h = 640, 640
    specs = gga_tools(w, h)
    fallback = safe_action(Action("click", {"x": 9999, "y": 9999}), w, h, tools=specs)
    assert fallback.tool == "skip"
    assert fallback.params == {}
    assert fallback.meta.get("safety") == "validation_fallback"


@pytest.mark.parametrize(
    ("width", "height", "desc", "controls"),
    [
        (640, 640, "Stay on the green line.", "Press Space to start; use arrow keys to steer."),
        (1600, 1000, "Traverse a turn-based dungeon.", "Press any key to begin; use arrow keys for one grid step per press."),
        (1600, 900, "Dig out from your Core and survive.", "Click PLAY. Left-click to dig; right-click to move."),
    ],
)
def test_agent_outputs_always_pass_gga_validate(width: int, height: int, desc: str, controls: str) -> None:
    agent = Agent()
    specs = gga_tools(width, height)
    for step_idx in range(6):
        obs = _make_obs(
            width=width,
            height=height,
            elapsed_s=round(0.2 * (step_idx + 1), 2),
            description=desc,
            controls=controls,
            color=(step_idx * 35 % 255, 50, 90),
        )
        action = agent.step(obs, specs)
        assert isinstance(action, Action)
        # Validate directly with Kaggle's own protocol.validate
        gga_validate(action.tool, action.params, width, height)


def test_direct_file_load_matches_harness_loader() -> None:
    agent_file = Path(__file__).resolve().parents[1] / "src" / "gga_team" / "agent.py"
    loaded = load_agent(str(agent_file))
    obs = _make_obs()
    specs = gga_tools(640, 640)
    action = loaded.step(obs, specs)
    assert isinstance(action, Action)
    gga_validate(action.tool, action.params, 640, 640)
