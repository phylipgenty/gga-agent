"""The unstuck patch (eval/test_set/patches/unstuck.py), on a small stand-in for the baseline notebook's agent."""
import re
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval" / "test_set"))
from patches import unstuck  # noqa: E402


class Tracker:
    """The baseline's tracker, told what to see: the scene's shift and the player's place."""

    def __init__(self):
        self.prev, self.view = None, np.zeros((40, 40, 3), np.int16)
        self.shift, self.follow, self.spot, self.tracks, self.t = (0.0, 0.0, 1.0), False, None, [], 0.0

    def update(self, view, t, cmd=None, scene_change=False):
        self.prev, self.view, self.t = self.view, view, t

    def me_track(self):
        return self.spot and {"x": self.spot[0], "y": self.spot[1]}


def make_ns():
    class QwenAgent:
        def __init__(self):
            self._new_game()

        def _new_game(self):
            self.log, self.mode, self.ctl, self.turn_hold, self.notes = deque(maxlen=8), "act", None, False, ""
            self.ctl_track, self.run_entry, self.commit_until, self.frozen = Tracker(), None, 0.0, 0
            self.advice = ""

        def _ctl_step(self, frame, el, delta, refused, W, H, skey):
            self.mode = "ctl"
            return self._send(self.ops, W, H, el, skey), 0.0

        def _ctl_advice(self, out):
            self.advice = out

        def _send(self, ops, W, H, el, skey):
            self.log.append({"t": el, "cmd": ops, "key": skey, "ops": ops})
            keys, ms = re.fullmatch(r"hold (\S+) (\d+)", ops).groups()
            return SimpleNamespace(tool="sequence", params={"steps": [{"keys": keys.split("+"), "duration_ms": int(ms)}]})

        def _log_text(self, n):
            return "\n".join(f"  {e['cmd']}" for e in list(self.log)[-n:])

        def _plan_request(self, info, el, refused):
            return ("system", [], "request", "SCREEN:")

    return {"QwenAgent": QwenAgent, "coach_reads_menu": lambda notes: "menu" in notes, "BIG_CHANGE": 0.22,
            "ctl_scene_shift": lambda a, b: (int(b[0, 0, 0]) - int(a[0, 0, 0]), 0, 1.0),      # the first pixel tells the place
            "parse_program": lambda text: text, "Action": lambda tool: SimpleNamespace(tool=tool, params={})}


def play(ns, seconds, keys="d", moves=lambda t, sent: False, controller=True, before=lambda agent, t: None, scrolls=True):
    """Hold keys for a while; moves(t, keys now held) says whether the scene scrolls. Returns the agent and what it sent."""
    agent = ns["QwenAgent"]()
    agent.ctl, agent.ops = SimpleNamespace(last="", still=0) if controller else None, f"hold {keys} 1600"
    sent, held, agent.picture = [], "", np.zeros((40, 40, 3), np.int16)
    for i in range(int(seconds * 5)):
        t = round(i * 0.2, 1)
        before(agent, t)
        agent.run_entry = agent.log[-1] if agent.log else None      # what was sent last starts now
        agent.ctl_track.shift = (-20.0 if scrolls and i < 5 or moves(t, held) else 0.0, 0.0, 1.0)
        agent.ctl_track.update(agent.picture, t, None, scene_change=False)
        if controller:
            action = agent._ctl_step(None, t, 0.0, "", 800, 600, "k")[0]
        else:
            agent.mode = "act"
            action = agent._send(agent.ops, 800, 600, t, "k")
        if action.tool == "sequence":
            held = "+".join(action.params["steps"][0]["keys"])
            sent.append((t, held))
    return agent, sent


@pytest.mark.parametrize("controller", [True, False])
def test_a_stuck_player_is_freed_and_the_coach_is_told(controller):
    ns = make_ns()
    unstuck.apply(ns)
    free = []                                    # once it has stepped sideways, the way is open
    agent, sent = play(ns, 6, controller=controller, moves=lambda t, held: free or (held in "ws" and held and free.append(1)))
    assert [k for _, k in sent if k != "d"] in (["w"], ["s"])
    first = next(t for t, k in sent if k != "d")
    assert 2.0 <= first <= 2.6                   # the scene stops at 1.0 s
    assert unstuck.report()["escapes"] == 1 and unstuck.report()["failed"] == 0
    told = agent._plan_request({}, 6.0, "")[2]
    assert "holding d moved nothing" in told and "plan a route around it" in told
    assert "unstick" not in agent._plan_request({}, 7.0, "")[2]      # told once


def test_three_failed_tries_then_a_pause():
    ns = make_ns()
    unstuck.apply(ns)
    _, sent = play(ns, 14)
    steps = [k for _, k in sent if k != "d"]
    assert len(steps) == 3 and set(steps[:2]) == {"w", "s"} and steps[2] == "a"
    r = unstuck.report()
    assert (r["escapes"], r["failed"]) == (3, 3) and r["stuck"] > 10      # the failed steps count as stuck time as well


@pytest.mark.parametrize("reason", ["moving", "menu", "turns", "unclear", "never moved", "player moves", "camera limit"])
def test_it_stays_quiet(reason):
    ns = make_ns()
    unstuck.apply(ns)

    def before(agent, t):
        agent.notes = "menu" if reason == "menu" else ""
        agent.turn_hold = reason == "turns"
        if reason == "player moves":
            agent.ctl_track.follow, agent.ctl_track.spot = False, (int(100 + 40 * t), 500)
        if reason == "unclear":                  # most of the picture changes, and no scroll was measured
            agent.picture = np.full((40, 40, 3), round(t * 5) % 2 * 200, np.int16)
        if reason == "camera limit":             # the scene stands still, and one object walks on
            agent.ctl_track.tracks = [{"seen": t, "hist": [(1, 0, 8.0, 0.0)] * 24}]
        if reason == "never moved":
            agent.watch.responsive = False

    _, sent = play(ns, 8, moves=lambda t, held: reason == "moving", before=before,
                   scrolls=reason != "player moves")        # that one is a game with a fixed camera
    assert {k for _, k in sent} == {"d"} and unstuck.report()["escapes"] == 0


@pytest.mark.parametrize("stops", [False, True])
def test_a_slow_player_counts_as_moving(stops):
    """The tracker sees no scroll between two observations; only the look further back does."""
    ns = make_ns()
    unstuck.apply(ns)

    def before(agent, t):
        agent.picture = np.zeros((40, 40, 3), np.int16)
        agent.picture[0, 0] = -round(2 * (min(t, 4) if stops else t))

    agent, sent = play(ns, 8, before=before, scrolls=False)
    assert agent.watch.responsive and agent.watch.scrolls
    if stops:
        assert next(t for t, k in sent if k != "d") >= 5         # the last movement is at 3.8 s
    else:
        assert {k for _, k in sent} == {"d"} and unstuck.report()["stuck"] == 0


@pytest.mark.parametrize("seconds, trusted", [(2, True), (1, False)])
def test_a_vehicle_that_drives_where_it_faces(seconds, trusted):
    """Up is the throttle and the scene scrolls sideways; far enough, and the camera is taken to follow."""
    ns = make_ns()
    unstuck.apply(ns)
    agent, _ = play(ns, 6, keys="w", moves=lambda t, held: t < seconds)
    assert agent.watch.scrolls == trusted


def test_a_lively_background_does_not_hide_a_wall():
    """Stars that change 5% of the view, in a scene that changed far more while it scrolled, fast and then slowly."""
    ns = make_ns()
    unstuck.apply(ns)

    def before(agent, t):
        share = 0.4 if t < 0.6 else 0.12 if t < 1 else 0.05
        agent.picture = np.zeros((40, 40, 3), np.int16)
        agent.picture.reshape(-1, 3)[100:100 + int(share * 1600)] = round(t * 5) % 2 * 200

    _, sent = play(ns, 6, before=before)
    assert 2.0 <= next(t for t, k in sent if k != "d") <= 2.6


def test_counting_only_changes_nothing():
    ns = make_ns()
    undo = unstuck.apply(ns, act=False)
    agent, sent = play(ns, 8)
    agent._ctl_advice("```python\ndef control(s):\n    pass\n```")
    r = unstuck.report()
    assert {k for _, k in sent} == {"d"} and r["escapes"] == 0 and r["unlabelled"] == 1 and "CODE:" not in agent.advice
    assert 6 < r["stuck"] < 7.5 and 45 < r["stuck_s_per_min"] < 57
    undo()
    assert not hasattr(ns["QwenAgent"](), "watch")


@pytest.mark.parametrize("d, keys, steps", [
    ((1, 0), ["d"], ["s", "w", "a"]), ((0, -1), ["ArrowUp", "Space"], ["ArrowRight", "ArrowLeft", "ArrowDown"]),
    ((1, -1), ["d", "w"], ["d+s", "a+w", "a+s"])])
def test_escape_steps(d, keys, steps):
    assert ["+".join(unstuck.escape_keys(d, keys, i, 1)) for i in range(3)] == steps
    assert unstuck.direction(keys) == d


def test_held_keys_are_read_from_the_program():
    steps = [{"keys": ["a"], "duration_ms": 200}, {"keys": ["d", "Space"], "duration_ms": 600}, {"keys": [], "duration_ms": 0}]
    assert unstuck.held_between(steps, 0.4, 0.6) == ((1, 0), ["d", "Space"])
    assert unstuck.held_between(steps, 0.6, 1.0)[0] == (0, 0)          # released halfway
    taps = [{"keys": ["d"], "duration_ms": 70}, {"keys": [], "duration_ms": 40}] * 9
    assert unstuck.held_between(taps, 0.0, 0.2)[0] == (0, 0)           # tapping, as in 2048 or Sokoban, is not holding


CODE = "def control(s):\n    return 'tap a'"


@pytest.mark.parametrize("out, fixed", [
    (f"ACT: tap a\n```python\n{CODE}\n```", f"ACT: tap a\n\nCODE:\n```python\n{CODE}\n```"),
    (f"ACT: tap a\n{CODE}", f"ACT: tap a\n\nCODE:\n{CODE}"),
    (f"ACT: tap a\n**CODE:**\n{CODE}".replace("**CODE:**", "CODE:"), None), ("ACT: tap a\nCODE: none", None), ("ACT: tap a", None)])
def test_a_missing_code_label_is_added(out, fixed):
    assert unstuck.label_code(out) == (fixed or out)
