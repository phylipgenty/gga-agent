"""Tests verifying clean episodic state wipe and Coach thread teardown on game resets."""
from __future__ import annotations

import threading
import time

from gga.protocol import Observation, tools as gga_tools
from gga_team.agent import Agent


def _obs(
    elapsed_s: float,
    *,
    last_action: dict | None = None,
    description: str = "Stay on the green line.",
    controls: str = "Press Space to start; use arrow keys to steer.",
    image: bytes = b"frame_a",
) -> Observation:
    return Observation(
        image=image,
        elapsed_s=elapsed_s,
        info={
            "description": description,
            "controls": controls,
            "width": 640,
            "height": 640,
            "remaining_s": max(0.0, 60.0 - elapsed_s),
        },
        held={"keys": [], "buttons": [], "pointer": None},
        program_left_s=0.0,
        last_action=last_action or {},
        frame=max(4, round(elapsed_s * 20)),
    )


def test_memory_wipes_cleanly_when_elapsed_s_resets() -> None:
    agent = Agent()
    specs = gga_tools(640, 640)

    # Play several steps of episode 1 and pollute episodic memory
    agent.step(_obs(0.2, image=b"f1"), specs)
    agent.step(_obs(1.0, last_action={"tool": "press_key", "ok": True}, image=b"f2"), specs)
    agent.memory.mark_dead_key("q")
    agent.memory.mark_dead_click(120, 240)
    agent.memory.add_death_note("died on obstacle")
    agent.memory.add_coach_note("avoid orange")
    agent.memory.frozen_streak = 5
    ep1 = agent.memory.episode_id
    assert ep1 == 1
    assert agent.memory.step_count == 2
    assert "q" in agent.memory.dead_keys
    assert len(agent.memory.dead_clicks) == 1

    # New game starts: obs.elapsed_s drops near 0
    agent.step(_obs(0.2, last_action={}, image=b"new_game_f1"), specs)

    assert agent.memory.episode_id == ep1 + 1
    assert agent.memory.step_count == 1
    assert agent.memory.restarts == 0
    assert agent.memory.dead_keys == set()
    assert agent.memory.dead_clicks == set()
    assert agent.memory.post_death_notes == []
    assert agent.memory.coach_notes == []
    assert agent.memory.frozen_streak == 0
    assert agent.last_elapsed_s == 0.2


def test_memory_wipes_on_equal_elapsed_s_with_empty_last_action() -> None:
    """Covers the gga.protocol edge case where a game ends at its very first observation."""
    agent = Agent()
    specs = gga_tools(640, 640)

    agent.step(_obs(0.2, last_action={}, image=b"g1"), specs)
    agent.memory.mark_dead_key("z")
    ep1 = agent.memory.episode_id

    # Next game also arrives at elapsed_s == 0.2 with empty last_action {}
    agent.step(_obs(0.2, last_action={}, image=b"g2"), specs)

    assert agent.memory.episode_id == ep1 + 1
    assert agent.memory.step_count == 1
    assert agent.memory.dead_keys == set()


def test_episode_reset_cancels_coach_thread_and_clears_controller() -> None:
    agent = Agent()
    specs = gga_tools(640, 640)

    agent.step(_obs(0.2, image=b"f1"), specs)

    # Install a sandboxed controller and launch a long-running background coach task
    installed = agent.coach.install_controller(
        'def decide(state):\n    return {"tool": "press_key", "params": {"key": "ArrowUp"}}\n'
    )
    assert installed is True
    assert agent.coach.active_controller is not None

    cancelled = threading.Event()

    def _long_coach_task(stop_event: threading.Event) -> str | None:
        while not stop_event.is_set():
            time.sleep(0.005)
        cancelled.set()
        return "stale note from old episode"

    # Wait briefly if step 1's fast heuristic coach thread is still finishing
    deadline = time.monotonic() + 1.0
    while agent.coach.is_running and time.monotonic() < deadline:
        time.sleep(0.002)

    scheduled = agent.coach.maybe_schedule(_obs(0.6), agent.memory, custom_task=_long_coach_task)
    assert scheduled is True
    assert agent.coach.is_running is True

    # Trigger episode boundary via elapsed_s drop
    agent.step(_obs(0.2, last_action={}, image=b"new_ep"), specs)

    assert cancelled.wait(timeout=1.0), "Background Coach thread must receive stop signal on episode reset"
    assert agent.coach.active_controller is None
    assert "stale note from old episode" not in agent.memory.coach_notes


def test_in_episode_reload_rearms_opener_without_incrementing_episode() -> None:
    agent = Agent()
    specs = gga_tools(640, 640)

    agent.step(_obs(0.2, image=b"a"), specs)
    agent.step(_obs(0.6, last_action={"tool": "press_key", "ok": True}, image=b"b"), specs)
    assert agent.memory.opened is True
    ep_before = agent.memory.episode_id

    # Reload occurs while elapsed_s keeps increasing
    reload_obs = _obs(
        5.8,
        last_action={
            "tool": "sequence",
            "ok": True,
            "dropped": [{"tool": "sequence", "code": "reload", "reason": "reloaded"}],
        },
        image=b"c",
    )
    action = agent.step(reload_obs, specs)

    assert agent.memory.episode_id == ep_before
    assert agent.memory.restarts == 1
    assert action.meta.get("phase") == "opening"
