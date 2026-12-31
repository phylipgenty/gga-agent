"""Experiment: let the coach alone play games that wait for the player, with the keyboard too.

The baseline ("GGA Agent 0.429+") enters its turns mode only if the coach's move uses the mouse. So a keyboard
puzzle is always played "live": the fast actor keeps moving between the coach's plans, and in a mouse game every
key press or wait of the coach (restart, next hole, let the ball roll) hands the game to the actor again.
Its chained taps also come about every 100 ms, faster than many step-by-step games accept.

With the patch on:
1. MODE: turns is honoured for any move. A keyboard game that turns out to move by itself goes back to live.
2. In turns mode a tap is held for 100 ms and followed by 150 ms of nothing.
3. The coach is told both.

    from patches import turns
    undo = turns.apply(globals())      # in the baseline notebook, before the agent is created
"""
from __future__ import annotations

import re

TAP_MS, GAP_MS = 100, 150
LIVE_S = 60.0             # a game seen moving by itself gets no keyboard turns for this long
EDITS = (
    ("each move counts, and moves are made with the mouse (puzzles with few or limited moves, board and card games, "
     "turn-based strategy, golf or aiming between shots)",
     "and each move counts, made with the mouse or the keyboard (puzzles with few or limited moves, box pushing, "
     "step-by-step mazes and dungeons, board and card games, turn-based strategy, golf or aiming between shots)"),
    ("An ACT with no click or drag always plays live. In turns mode think each move through",
     "Stay in turns for the whole puzzle, also when your ACT only presses a key, restarts or waits. In turns mode each "
     "tap takes a quarter of a second, so one ACT can hold up to 20 taps (tap KEY N, joined with ;): once you know "
     "the route, send all of it. Think each move through"),
)


def edit_prompt(text: str) -> str:
    for old, new in EDITS:
        if text.count(old) != 1:
            raise ValueError(f"the baseline's coach prompt has changed: {old[:50]!r} occurs {text.count(old)} times")
        text = text.replace(old, new)
    return text


def apply(ns: dict):
    """Patch the baseline's classes in its notebook namespace; returns a function that takes the patch off."""
    prompt = edit_prompt(ns["SYSTEM_PLAN"])        # first: if it fails, nothing has been patched
    agent, compiler = ns["QwenAgent"], ns["Compiler"]
    saved = (agent._turn_advice, agent._send, compiler, ns["SYSTEM_PLAN"])

    class SpacedTaps(compiler):
        on = False

        def sequence(self, ops):
            if self.on:
                spaced = []
                for op in ops:
                    if op["op"] == "tap":
                        press = {"op": "hold", "keys": [op["key"]], "buttons": [], "xy": None, "ms": TAP_MS}
                        spaced += [press, {"op": "wait", "ms": GAP_MS}] * op["n"]
                    else:
                        spaced.append(op)
                ops = spaced
            return super().sequence(ops)

    def _send(self, ops, *args):
        SpacedTaps.on = self.mode == "turn"
        try:
            return saved[1](self, ops, *args)
        finally:
            SpacedTaps.on = False

    def _turn_advice(self, fields):
        mode = re.sub(r"[^a-z]", " ", fields.get("MODE", "").lower()).split()
        ops = ns["parse_program"]("ACT: " + fields["ACT"]) if fields.get("ACT") else []
        busy = self.ctl is not None and self.ctl.on
        self.turn_live_prev, self.turn_live = self.turn_live, 0.0
        mouse = any(o["op"] in ("click", "clicks", "drag") or (o["op"] == "hold" and o["buttons"]) for o in ops)
        if self.turn_hold and self.turn_live_prev >= ns["TURN_LIVE_EPS"]:
            self.live_until = (self.game_epoch, self.last_elapsed + LIVE_S)
        epoch, until = getattr(self, "live_until", (None, 0.0))
        live = epoch == self.game_epoch and self.last_elapsed < until
        if mode and mode[0].startswith("turn") and not busy and (mouse or not live):
            self.turn_hold, self.turn_until = True, None
            self.turn_ops = ops or ns["parse_program"]("wait 300")
            self.turn_t = self.last_elapsed
        else:
            self.turn_hold, self.turn_ops, self.turn_until = False, None, None

    agent._turn_advice, agent._send = _turn_advice, _send
    ns["Compiler"], ns["SYSTEM_PLAN"] = SpacedTaps, prompt

    def undo():
        agent._turn_advice, agent._send, ns["Compiler"], ns["SYSTEM_PLAN"] = saved

    return undo
