"""Safety tests: frozen-frame unsticker, timeout guards, exception->skip, refusals, fast-skip."""
from __future__ import annotations

import io
import time

import pytest
from PIL import Image

from gga.protocol import Action, Observation, tools as gga_tools, validate as gga_validate
from gga_team.agent import Agent
from gga_team.coach import SandboxedController, SandboxedControllerError
from gga_team.safety import run_with_timeout


def _solid_jpeg(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _obs(
    elapsed_s: float,
    *,
    image: bytes,
    program_left_s: float = 0.0,
    last_action: dict | None = None,
) -> Observation:
    return Observation(
        image=image,
        elapsed_s=elapsed_s,
        info={
            "description": "Stay on the green line.",
            "controls": "Press Space to start; use arrow keys to steer.",
            "width": 640,
            "height": 640,
            "remaining_s": max(0.0, 60.0 - elapsed_s),
        },
        frames=[(elapsed_s, image)],
        held={"keys": [], "buttons": [], "pointer": None},
        program_left_s=program_left_s,
        last_action=last_action or {},
        frame=max(4, round(elapsed_s * 20)),
    )


def test_frozen_screen_triggers_unsticker_and_produces_valid_actions() -> None:
    agent = Agent(config={"safety": {"frozen_frame_limit": 3}})
    specs = gga_tools(640, 640)
    static_img = _solid_jpeg((30, 30, 30))

    actions: list[Action] = []
    for i in range(6):
        obs = _obs(round(0.2 * (i + 1), 2), image=static_img)
        act = agent.step(obs, specs)
        gga_validate(act.tool, act.params, 640, 640)
        actions.append(act)

    unsticker_actions = [a for a in actions if a.meta.get("safety") == "unsticker"]
    assert len(unsticker_actions) >= 2
    assert agent.memory.frozen_streak >= 3


def test_timeout_guard_returns_skip_well_before_90s_limit() -> None:
    def _slow_decision() -> Action:
        time.sleep(2.0)
        return Action("press_key", {"key": "Space"})

    t0 = time.perf_counter()
    action = run_with_timeout(_slow_decision, timeout_s=0.05)
    elapsed = time.perf_counter() - t0

    assert action.tool == "skip"
    assert action.params == {}
    assert action.meta.get("safety") == "timeout"
    assert elapsed < 0.5


def test_agent_decision_timeout_guard_and_exception_wrapper() -> None:
    agent = Agent(config={"safety": {"decision_timeout_s": 0.05}})
    specs = gga_tools(640, 640)
    img = _solid_jpeg((10, 20, 30))

    # 1. Simulate a hung _decide exceeding decision_timeout_s
    agent._decide = lambda obs, tools: (time.sleep(0.5), Action("skip", {}))[1]  # type: ignore[method-assign]
    act_timeout = agent.step(_obs(0.2, image=img), specs)
    assert act_timeout.tool == "skip"
    assert act_timeout.meta.get("safety") == "timeout"

    # 2. Simulate an uncaught exception in _decide
    def _boom(obs, tools):
        raise RuntimeError("synthetic model crash")

    agent._decide = _boom  # type: ignore[method-assign]
    act_exc = agent.step(_obs(0.4, image=img), specs)
    assert act_exc.tool == "skip"
    assert act_exc.meta.get("safety") == "exception"
    assert act_exc.meta.get("error_class") == "RuntimeError"


def test_refused_actions_are_logged_and_blacklisted() -> None:
    agent = Agent()
    specs = gga_tools(640, 640)

    # First step sends opening Space press
    a1 = agent.step(_obs(0.2, image=_solid_jpeg((10, 10, 10))), specs)
    assert a1.tool == "press_key"
    sent_key = a1.params["key"]

    # Harness reports refusal on next observation
    agent.step(
        _obs(
            0.4,
            image=_solid_jpeg((20, 20, 20)),
            last_action={"tool": "press_key", "ok": False, "error": "refused test"},
        ),
        specs,
    )

    assert agent.memory.total_refusals == 1
    assert agent.memory.consecutive_refusals == 1
    assert agent.memory.is_dead_key(sent_key)
    assert len(agent.memory.refused_log) == 1


def test_non_blocking_sequence_fast_skip_is_under_5ms() -> None:
    agent = Agent(config={"coach": {"enabled": False}})
    specs = gga_tools(640, 640)

    # Opening step + first real-time sequence step
    agent.step(_obs(0.2, image=_solid_jpeg((10, 20, 30))), specs)
    seq_action = agent.step(_obs(0.4, image=_solid_jpeg((40, 50, 60))), specs)
    assert seq_action.tool == "sequence"

    # Next turn arrives while sequence still has 0.35s remaining -> fast skip in <5 ms
    t0 = time.perf_counter()
    skip_action = agent.step(
        _obs(0.6, image=_solid_jpeg((70, 80, 90)), program_left_s=0.35, last_action={"tool": "sequence", "ok": True}),
        specs,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert skip_action.tool == "skip"
    assert skip_action.params == {}
    assert skip_action.meta.get("fast_skip") is True
    assert elapsed_ms < 5.0, f"Fast skip took {elapsed_ms:.2f} ms (target <5 ms)"


def test_sandboxed_controller_blocks_imports_and_enforces_timeout() -> None:
    with pytest.raises(SandboxedControllerError):
        SandboxedController("import os\ndef decide(state):\n    return None\n")

    with pytest.raises(SandboxedControllerError):
        SandboxedController("def decide(state):\n    return open('x').read()\n")

    slow = SandboxedController(
        "def decide(state):\n"
        "    x = 0\n"
        "    for i in range(10**8):\n"
        "        x += i\n"
        "    return {'tool': 'skip', 'params': {}}\n",
        timeout_ms=10.0,
        max_errors=1,
    )
    assert slow.decide({"step": 1}) is None
    assert slow.disabled is True
