"""The coach-move patch (eval/test_set/patches/coach_move.py), on a small stand-in for the baseline notebook's agent."""
import re
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval" / "test_set"))
from patches import coach_move  # noqa: E402


def parse(text):
    """The baseline's command language, as far as these tests need it."""
    ops = []
    for part in text.removeprefix("ACT: ").split(";"):
        verb, *args = part.split() or [""]
        if verb == "tap":
            ops.append({"op": "tap", "key": args[0], "n": int(args[1]) if len(args) > 1 else 1})
        elif verb == "click":
            ops.append({"op": "click", "xy": (int(args[0]), int(args[1])), "b": "left"})
        elif verb == "wait":
            ops.append({"op": "wait", "ms": int(args[0])})
    return ops


def fmt(ops):
    return "; ".join(" ".join([o["op"], *map(str, o.get("xy") or [o.get("key", o.get("ms"))])]) + (f" {o['n']}" if o.get("n", 1) > 1 else "")
                     for o in ops)


@pytest.fixture
def ns():
    class QwenAgent:
        def __init__(self):
            self._new_game()

        def _new_game(self):
            self.log, self.mode, self.ctl, self.turn_hold = deque(maxlen=8), "act", None, False
            self.frozen, self.last_prog_s = 0, 4.0

        def _read_advice(self, out, el, *, allow_actions=True):
            if allow_actions:
                self._turn_advice({})

        def _turn_advice(self, fields):
            pass

        def _act_prompt(self, info, el, refused, skey):
            return f"NOTES\n{self._warnings(refused, skey)}\nThe screenshot is NOW. Your commands:"

        def _plan_request(self, info, el, refused):
            return ("system", ["image"], "request", "SCREEN:")

        def _warnings(self, refused, skey):
            return "REPEATED" if self._looping() else ""

        def _looping(self):
            return len(self.log) >= 4 and len({e["cmd"] for e in list(self.log)[-4:]}) == 1

        def _log_text(self, n):
            return "baseline"

        def _send(self, ops, W, H, el, skey):
            self.log.append({"t": el, "cmd": fmt(ops), "change": None, "key": "level", "ops": ops, "commit": 1.5})
            return SimpleNamespace(tool="sequence")

    space = {"QwenAgent": QwenAgent, "parse_program": parse, "fmt_program": fmt, "SYSTEM_ACT": "a\n" + coach_move.ACT_EDIT[0],
             "SYSTEM_PLAN": " ".join(old for old, _ in coach_move.PLAN_EDITS)}
    space["undo"] = coach_move.apply(space)
    return space


def advise(ns, act, mode="live", **kw):
    agent = ns["QwenAgent"]()
    agent._read_advice(f"SCREEN: x\nMODE: {mode}\nACT: {act}", 10.0, **kw)
    return agent


def reply(ns, agent, text, el=12.0):
    """One actor reply; returns the prompt it answered."""
    prompt = agent._act_prompt({}, el, "", "level")
    agent._send(ns["parse_program"](text), 1280, 800, el, "level")
    return prompt


def test_the_actor_is_shown_the_move_and_plays_it_with_one_word(ns):
    agent = advise(ns, "tap a 3; click 500 500")
    prompt = reply(ns, agent, "COACH")
    assert "COACH'S MOVE, thought out 2 s ago, not played yet: tap a 3; click 500 500" in prompt
    assert prompt.endswith("The screenshot is NOW. Your commands:")
    assert agent.log[-1]["cmd"] == "tap a 3; click 500 500" and agent.log[-1]["who"] == "coach's move"
    assert "do not repeat it" in reply(ns, agent, "tap b")
    assert agent._plan_request({}, 15.0, "")[2].endswith("Your last ACT (tap a 3; click 500 500) was played at t=12s.")
    assert "[coach's move]" in agent._log_text(8) and "[player]: tap b" in agent._log_text(8)
    assert coach_move.report() == {"played": 1, "offered": 1, "played_share": 1.0}


@pytest.mark.parametrize("text, fate", [
    ("click 540 470", "played"), ("click 700 500", "waiting"), ("tap a; click 500 500", "played"), ("tap a", "waiting")])
def test_a_corrected_position_is_still_the_move(ns, text, fate):
    agent = advise(ns, "click 500 500")
    reply(ns, agent, text)
    assert agent.cm["fate"] == fate


def test_part_of_a_move_is_reported_as_part(ns):
    agent = advise(ns, "tap a 3")
    reply(ns, agent, "tap a")
    assert agent.cm["fate"] == "partly" and coach_move.report()["played_share"] == 0.0


def test_a_refused_move_expires_and_the_coach_is_told(ns):
    agent = advise(ns, "tap a")
    prompts = [reply(ns, agent, "tap b") for _ in range(4)]
    assert ["COACH'S MOVE" in p for p in prompts] == [True, True, True, False]
    assert "was NOT played" in agent._plan_request({}, 15.0, "")[2]
    assert ns["parse_program"]("COACH") == []           # no move on offer: the word means nothing


def test_the_player_may_wait_only_in_turns(ns):
    assert "wait 300" not in reply(ns, advise(ns, "tap a", "live"), "COACH")
    agent = advise(ns, "tap a 9", "turns")
    reply(ns, agent, "COACH")
    assert agent.log[-1]["commit"] == 4.0               # a long chain is not cut short
    agent.frozen = 9
    prompts = [reply(ns, agent, "wait 300") for _ in range(6)]
    assert all("answer: wait 300" in p and "REPEATED" not in p for p in prompts) and agent.frozen == 0
    assert agent._looping()                             # still asks the coach early


@pytest.mark.parametrize("fate, act, setup", [
    ("late", "tap a", {"allow_actions": False}), ("none", "wait 300", {}), ("none", "", {})])
def test_moves_that_are_not_offered(ns, fate, act, setup):
    agent = advise(ns, act, **setup)
    assert agent.cm["fate"] == fate and "COACH'S MOVE" not in reply(ns, agent, "tap b")
    assert coach_move.report()["offered"] == 0


def test_controllers_and_mouse_turns_keep_the_floor(ns):
    for attribute, value, fate in (("ctl", SimpleNamespace(on=True), "controller"), ("turn_hold", True, "turns")):
        agent = ns["QwenAgent"]()
        setattr(agent, attribute, value)
        agent._read_advice("MODE: turns\nACT: tap a", 1.0)
        assert agent.cm["fate"] == fate
    assert "Your last ACT" not in agent._plan_request({}, 2.0, "")[2]


def test_a_new_game_forgets_the_move(ns):
    agent = advise(ns, "tap a")
    agent._new_game()
    assert "COACH'S MOVE" not in reply(ns, agent, "tap b")


def test_undo_and_a_changed_baseline(ns):
    ns.pop("undo")()
    before, methods = dict(ns), dict(vars(ns["QwenAgent"]))
    coach_move.apply(ns)()
    assert dict(ns) == before and dict(vars(ns["QwenAgent"])) == methods
    ns["SYSTEM_ACT"] = "changed"
    with pytest.raises(ValueError, match="prompt has changed"):
        coach_move.apply(ns)
    assert dict(vars(ns["QwenAgent"])) == methods


def test_the_edits_name_no_game():
    text = Path(coach_move.__file__).read_text(encoding="utf-8")
    assert not re.search(r"sokoban|klondike|puttlab|2048|elematter|froggit", text, re.I)


@pytest.mark.parametrize("fates, runs", [(["played"] * 6 + ["missed"] * 4, ["check", "coach-move"]),
                                         (["played"] * 5 + ["partly"] * 5, ["check"]), ([], ["check"])])
def test_the_cell_goes_on_only_if_the_moves_are_played(ns, monkeypatch, fates, runs):
    source = (Path(coach_move.__file__).parents[1] / "cells" / "exp3_coach_move.py").read_text(encoding="utf-8")
    labels = []

    def run(label, **kw):
        labels.append(label)
        coach_move.MOVES.extend({"fate": f} for f in fates)

    ending = source[source.index("both = dict("):]
    monkeypatch.setattr(coach_move, "MOVES", [])
    client = SimpleNamespace(client=None)
    exec(ending, {"runner": SimpleNamespace(run=run), "coach_move": coach_move, "MANAGER": None, "BACKGROUND_COACH": client,
                  "notes": None})
    assert labels == runs
