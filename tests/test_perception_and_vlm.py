"""Tests for generalist perception, button detection, control probing, and structured VLM parsing."""
from __future__ import annotations

import io
import time

from PIL import Image, ImageDraw

from gga.protocol import Observation, tools as gga_tools, validate as gga_validate
from gga_team.actor import parse_vlm_action
from gga_team.agent import Agent
from gga_team.coach import Coach, CoachConfig, parse_coach_response
from gga_team.memory import EpisodeMemory
from gga_team.perception import Perception
from gga_team.server_client import LocalLLMClient, ServerConfig


def _encode(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _sprite_frame(cx: int, cy: int, w: int = 320, h: int = 180, size: int = 24) -> bytes:
    img = Image.new("RGB", (w, h), (15, 15, 25))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(cx - size // 2, cy - size // 2), (cx + size // 2, cy + size // 2)], fill=(240, 240, 240))
    return _encode(img)


def _obs(
    elapsed_s: float,
    image: bytes,
    *,
    width: int = 320,
    height: int = 180,
    frames: list[tuple[float, bytes]] | None = None,
    last_action: dict | None = None,
    controls: str = "Press Space to start; use arrow keys to steer.",
) -> Observation:
    return Observation(
        image=image,
        elapsed_s=elapsed_s,
        info={
            "description": "Generalist test game.",
            "controls": controls,
            "width": width,
            "height": height,
            "remaining_s": 50.0,
        },
        frames=frames if frames is not None else [(elapsed_s, image)],
        held={"keys": [], "buttons": [], "pointer": None},
        program_left_s=0.0,
        last_action=last_action or {},
        frame=max(4, round(elapsed_s * 20)),
    )


def test_perception_tracks_moving_sprite_centroid_and_velocity() -> None:
    perc = Perception()
    f1 = _sprite_frame(80, 90)
    f2 = _sprite_frame(140, 90)
    f3 = _sprite_frame(200, 90)

    perc.analyze(_obs(0.2, f1))
    r2 = perc.analyze(_obs(0.4, f2))
    r3 = perc.analyze(_obs(0.6, f3))

    assert r2.motion_centroid is not None
    assert r3.motion_centroid is not None
    assert r3.motion_centroid[0] > r2.motion_centroid[0]
    assert r3.motion_vector[0] > 20.0
    assert abs(r3.motion_vector[1]) < 15.0
    assert r3.motion_bbox is not None
    assert r3.scene_changed is False


def test_perception_detects_off_center_button_candidate() -> None:
    w, h = 640, 360
    img = Image.new("RGB", (w, h), (10, 12, 18))
    draw = ImageDraw.Draw(img)
    # Draw a bright high-contrast PLAY button at (440, 230)
    draw.rectangle([(380, 205), (500, 255)], fill=(240, 200, 40), outline=(255, 255, 255), width=4)
    raw = _encode(img)

    perc = Perception()
    res = perc.analyze(_obs(0.2, raw, width=w, height=h), detect_buttons=True)
    assert len(res.button_candidates) >= 1
    top_x, top_y = res.button_candidates[0]
    assert 340 <= top_x <= 540
    assert 170 <= top_y <= 290


def test_grid_annotation_and_history_strip_produce_valid_jpegs() -> None:
    f1 = _sprite_frame(60, 60)
    f2 = _sprite_frame(160, 90)
    f3 = _sprite_frame(240, 120)

    annotated = Perception.annotate_grid_jpeg(f2, viewport_w=1600, viewport_h=900)
    with Image.open(io.BytesIO(annotated)) as im:
        assert im.format == "JPEG"
        assert im.size[0] > 0 and im.size[1] > 0

    strip = Perception.make_history_strip([(0.2, f1), (0.4, f2)], f3, max_panels=3, panel_width=160, panel_height=90)
    with Image.open(io.BytesIO(strip)) as im:
        assert im.format == "JPEG"
        assert im.size[0] == 160 * 3


def test_parse_vlm_action_clamps_bounds_and_normalizes_keys() -> None:
    act_click = parse_vlm_action('```json\n{"tool": "click", "params": {"x": 9999, "y": -50}}\n```', 640, 480)
    assert act_click is not None
    assert act_click.tool == "click"
    assert act_click.params == {"x": 639, "y": 0}
    gga_validate(act_click.tool, act_click.params, 640, 480)

    act_seq = parse_vlm_action(
        'Here is the move: {"tool": "sequence", "params": {"steps": [{"keys": ["up", "KeyD"], "x": 700, "y": 500}]}}',
        640,
        480,
    )
    assert act_seq is not None
    assert act_seq.params["steps"][0]["keys"] == ["ArrowUp", "d"]
    assert act_seq.params["steps"][0]["x"] == 639
    assert act_seq.params["steps"][0]["y"] == 479
    gga_validate(act_seq.tool, act_seq.params, 640, 480)


def test_parse_coach_response_and_installs_sandboxed_controller() -> None:
    raw = (
        '```json\n'
        '{"phase": "playing", '
        '"strategy": "Steer toward green center line.", '
        '"menu_click": [320, 400], '
        '"restart_key": "Space", '
        '"controller_code": "def decide(state):\\n    return {\\"tool\\": \\"press_key\\", \\"params\\": {\\"key\\": \\"ArrowLeft\\"}}"}\n'
        '```'
    )
    plan = parse_coach_response(raw)
    assert plan.phase == "playing"
    assert plan.menu_click == (320, 400)
    assert plan.restart_key == "Space"
    assert plan.controller_code is not None

    # Mock an enabled LocalLLMClient returning the structured JSON plan
    client = LocalLLMClient(ServerConfig(enabled=True))
    client.chat_completion_sync = lambda messages, **kwargs: raw  # type: ignore[method-assign]

    coach = Coach(CoachConfig(enabled=True, plan_interval_steps=1), client=client)
    mem = EpisodeMemory(episode_id=1, step_count=1)
    coach.maybe_schedule(_obs(0.2, _sprite_frame(100, 90)), mem, force=True)

    # Wait briefly for background thread to finish
    deadline = time.monotonic() + 2.0
    while coach.is_running and time.monotonic() < deadline:
        time.sleep(0.01)

    coach.sync_to_memory(mem)
    assert mem.coach_phase == "playing"
    assert mem.coach_strategy == "Steer toward green center line."
    assert mem.coach_menu_click == (320, 400)
    assert coach.active_controller is not None
    ctrl_act = coach.query_controller({"step": 2})
    assert ctrl_act is not None
    assert ctrl_act.tool == "press_key"
    assert ctrl_act.params == {"key": "ArrowLeft"}


def test_control_prober_populates_action_effects_in_memory() -> None:
    agent = Agent(config={"coach": {"enabled": False}})
    specs = gga_tools(320, 180)

    # Step 1: opener (Space)
    agent.step(_obs(0.2, _sprite_frame(80, 90)), specs)
    # Steps 2..5: prober tests movement keys and records empirical visual effects
    for idx, x_pos in enumerate((110, 140, 170, 200), start=2):
        act = agent.step(
            _obs(round(0.2 * idx, 2), _sprite_frame(x_pos, 90), last_action={"tool": "sequence", "ok": True}),
            specs,
        )
        gga_validate(act.tool, act.params, 320, 180)

    assert len(agent.memory.action_effects) >= 2
    assert any(sig.startswith("key:") for sig in agent.memory.action_effects)
