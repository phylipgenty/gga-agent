"""The turns patch (eval/test_set/patches/turns.py), on a small stand-in for the baseline notebook's classes."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval" / "test_set"))
from patches import turns  # noqa: E402


def parse(text):
    ops = []
    for part in text.removeprefix("ACT: ").split(";"):
        verb, *args = part.split()
        if verb == "tap":
            ops.append({"op": "tap", "key": args[0], "n": int(args[1]) if len(args) > 1 else 1})
        else:
            ops.append({"op": verb, "ms": 300})
    return ops


@pytest.fixture
def ns():
    class Compiler:
        def sequence(self, ops):
            return [(o["op"], o.get("ms"), o.get("n")) for o in ops]

    class QwenAgent:
        ctl = None
        turn_hold, turn_live, game_epoch, last_elapsed, mode = False, 0.0, 1, 10.0, "act"

        def _turn_advice(self, fields):
            raise AssertionError("not patched")

        def _send(self, ops):
            return space["Compiler"]().sequence(ops)

    space = {"Compiler": Compiler, "QwenAgent": QwenAgent, "parse_program": parse, "TURN_LIVE_EPS": 0.008,
             "SYSTEM_PLAN": " | ".join(old for old, _ in turns.EDITS)}
    return space


def test_keyboard_moves_and_waits_keep_turns(ns):
    turns.apply(ns)
    agent = ns["QwenAgent"]()
    for act in ("tap w 3; tap a", "tap r", "wait 1000", ""):
        agent._turn_advice({"MODE": "turns", "ACT": act})
        assert agent.turn_hold and agent.turn_ops, act
    agent._turn_advice({"MODE": "live", "ACT": "tap w"})
    assert not agent.turn_hold


def test_a_game_that_moves_by_itself_goes_live_for_a_while(ns):
    turns.apply(ns)
    agent = ns["QwenAgent"]()
    move, click = {"MODE": "turns", "ACT": "tap w"}, {"MODE": "turns", "ACT": "click"}
    agent._turn_advice(move)
    agent.turn_live = 0.05
    agent._turn_advice(move)
    assert not agent.turn_hold
    agent._turn_advice(move)                   # still blocked on the next reply
    assert not agent.turn_hold
    agent._turn_advice(click)                  # mouse moves keep the baseline's rule
    assert agent.turn_hold
    agent.turn_live, agent.last_elapsed = 0.0, 10.0 + turns.LIVE_S
    agent._turn_advice(move)
    assert agent.turn_hold


def test_taps_are_spaced_in_turns_only(ns):
    turns.apply(ns)
    agent = ns["QwenAgent"]()
    assert agent._send(parse("tap w 2")) == [("tap", None, 2)]
    agent.mode = "turn"
    assert agent._send(parse("tap w 2")) == [("hold", 100, None), ("wait", 150, None)] * 2


def test_undo_and_changed_prompt(ns):
    before = dict(ns), dict(vars(ns["QwenAgent"]))
    undo = turns.apply(ns)
    assert ns["SYSTEM_PLAN"] != before[0]["SYSTEM_PLAN"]
    undo()
    assert dict(ns) == before[0] and dict(vars(ns["QwenAgent"])) == before[1]
    ns["SYSTEM_PLAN"] = "something else"
    with pytest.raises(ValueError, match="prompt has changed"):
        turns.apply(ns)
    assert dict(vars(ns["QwenAgent"])) == before[1]
