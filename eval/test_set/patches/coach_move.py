"""Experiment: the actor plays the coach's exact move, and the coach is told what was played.

The baseline's coach ends each reply with a move (ACT), but outside turns mode the move is thrown away: it is not
played, the actor is not shown it, and the coach is not told. It then sees other inputs in its log.

With the patch on:
1. The actor sees the coach's move for up to TRIES replies. It answers COACH to play it exactly, or writes it with
   corrected positions. (Its replies are cut at 56 tokens, too short to copy a long move.)
2. Between moves it is asked to make only inputs that serve the plan; when the coach says MODE: turns, it may wait.
3. The log says who made each input, and the coach is told what became of its last move.
Turns mode with the mouse and coach-written controllers work as before.

    from patches import coach_move
    undo = coach_move.apply(globals())      # in the baseline notebook, before the agent is created
    coach_move.report()                     # what became of the coach's moves so far
"""
from __future__ import annotations

import collections
import copy
import re

TRIES = 3            # actor replies that are offered the same move
NEAR = 80            # a click this close to the coach's (0-999 grid) is the same click, corrected
METHODS = ("_new_game", "_read_advice", "_turn_advice", "_act_prompt", "_plan_request", "_warnings", "_looping",
           "_log_text", "_send")
WHO = {"act": "player", "repeat": "player", "turn": "coach's move", "ctl": "controller", "unstick": "automatic probe",
       "no-model": "automatic probe"}
FATE = {
    "waiting": "has not been played yet",
    "played": "was played",
    "partly": "was only partly played",
    "missed": "was NOT played: the player judged that it no longer fitted the screen",
    "controller": "was NOT played: your controller plays",
    "late": "was NOT played: the screen had changed completely before your reply came",
    "none": "held no input to play",
}
ACT_EDIT = ("- Follow the brief, the controls, and the NOTES from your coach.",
            "- Follow the brief, the controls, and the NOTES from your coach. When a COACH'S MOVE is shown, play it first: answer "
            "with the one word COACH to play it exactly as written, or write it yourself with corrected positions if things have moved. "
            "Between the coach's moves make only inputs that carry out its PLAN; other inputs undo its work.")
PLAN_EDITS = (
    ("a fast player follows your PLAN several times a second until your next reply.",
     "a fast player, your own helper, plays your ACT once if it still fits the screen, then follows your PLAN several times a second "
     "until your next reply. The log marks its inputs [player]: they are neither a bot nor a fault, so if they hurt, write a clearer PLAN "
     "(exact keys or positions, and what not to touch)."),
    ("An ACT with no click or drag always plays live.",
     "With turns and an ACT of keys only, the player plays your ACT and then waits, unless your PLAN gives it a next step."),
)
MOVES: list[dict] = []      # every coach move of the run, for report()


def edit(text: str, edits) -> str:
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError(f"the baseline's prompt has changed: {old[:50]!r} occurs {text.count(old)} times")
        text = text.replace(old, new)
    return text


def report(moves=None) -> dict:
    """Counts of what became of the coach's moves; played_share is over the moves the actor was offered."""
    moves = MOVES if moves is None else moves
    fates = collections.Counter(m["fate"] for m in moves)
    offered = sum(fates[f] for f in ("played", "partly", "missed"))
    return {**fates, "offered": offered, "played_share": round(fates["played"] / offered, 3) if offered else None}


def steps_of(ops: list[dict]) -> list[dict]:
    """The inputs that matter, with "tap KEY 3" as three taps."""
    return [o for o in ops if o["op"] not in ("wait", "move", "clear") for _ in range(o["n"] if o["op"] == "tap" else 1)]


def same(a: dict, b: dict) -> bool:
    """Is b the coach's input a, perhaps with a corrected position?"""
    kinds = [{"clicks": "click", "hold": "keys", "tap": "keys"}.get(o["op"], o["op"]) for o in (a, b)]
    if kinds[0] != kinds[1]:
        return False
    keys = [sorted(o.get("keys") or [o.get("key", "")]) + list(o.get("buttons") or ()) + [o.get("b", "left"), o.get("text")]
            for o in (a, b)]
    return keys[0] == keys[1] and all(max(abs(p - q) for p, q in zip(a[k], b[k])) <= NEAR
                                      for k in ("xy", "xy2") if a.get(k) and b.get(k))


def share_played(move: list[dict], ops: list[dict]) -> float:
    """Share of the move's inputs that ops makes, in the same order."""
    wanted, found = steps_of(move), 0
    rest = iter(steps_of(ops))
    for step in wanted:
        if not any(same(step, o) for o in rest):
            break
        found += 1
    return found / len(wanted) if wanted else 0.0


def apply(ns: dict):
    """Patch the baseline's agent in its notebook namespace; returns a function that takes the patch off."""
    agent, parse, fmt = ns["QwenAgent"], ns["parse_program"], ns["fmt_program"]
    names = ("SYSTEM_ACT", "SYSTEM_PLAN", "parse_program")
    old = {name: ns[name] for name in names}
    act_prompt, plan_prompt = edit(old["SYSTEM_ACT"], [ACT_EDIT]), edit(old["SYSTEM_PLAN"], PLAN_EDITS)
    saved = {name: getattr(agent, name) for name in METHODS}      # first: if anything is missing, nothing is patched
    MOVES.clear()
    offer: list[dict] = []        # the move the actor is being asked about right now

    def parse_program(text):
        """COACH stands for the offered move, also when the actor adds more commands after it."""
        word = re.match(r"[\W_]*coach\b(?:'s move)?[\W_]*(.*)", text or "", re.I | re.S)
        if not (offer and word):
            return parse(text)
        return (copy.deepcopy(offer[0]["ops"]) + parse(word[1]))[:12]

    def _new_game(self):
        self.cm = None
        self.cm_quiet = False
        saved["_new_game"](self)

    def _read_advice(self, out, el, *, allow_actions=True):
        act = re.search(r"(?m)^\s*ACT\s*:\s*(.*)", out)
        ops = parse("ACT: " + act[1]) if act and act[1].strip() else []
        mode = re.search(r"(?m)^\s*MODE\s*:\W*(\w+)", out)
        self.cm = {"ops": ops, "cmd": fmt(ops), "t": el, "fate": "late", "tries": 0, "best": 0.0, "at": None,
                   "turns": bool(mode) and mode[1].lower().startswith("turn")}
        MOVES.append(self.cm)
        saved["_read_advice"](self, out, el, allow_actions=allow_actions)     # calls _turn_advice if the move may play

    def _turn_advice(self, fields):
        saved["_turn_advice"](self, fields)
        move = self.cm
        if move is not None:
            move["fate"] = ("none" if not steps_of(move["ops"]) else
                            "controller" if self.ctl is not None and self.ctl.on else
                            "turns" if self.turn_hold else "waiting")

    def idle(self):
        """The player is waiting for the coach, as asked."""
        return bool(self.cm and self.cm["turns"] and self.log and self.log[-1].get("idle"))

    def _act_prompt(self, info, el, refused, skey):
        text, move = saved["_act_prompt"](self, info, el, refused, skey), self.cm
        offer.clear()
        add = []
        if move is not None and move["fate"] == "waiting":
            offer.append(move)
            add.append(f"COACH'S MOVE, thought out {max(0.0, el - move['t']):.0f} s ago, not played yet: {move['cmd']}\n"
                       "Answer COACH to play it exactly, or write it with corrected positions. Skip it only if it no longer fits "
                       "the screen.")
        elif move is not None and move["fate"] in ("played", "partly"):
            add.append(f"The coach's move ({move['cmd'][:120]}) {FATE[move['fate']]} at t={move['at']:.0f}s: do not repeat it, carry on "
                       "with the PLAN.")
        if move is not None and move["turns"] and not offer:
            add.append("The game waits for you. If the PLAN gives no next step, answer: wait 300")
        if not add:
            return text
        head, mark, tail = text.rpartition("\nThe screenshot is NOW.")
        return head + "\n" + "\n".join(add) + mark + tail if mark else text + "\n" + "\n".join(add)

    def _plan_request(self, info, el, refused):
        request, move = list(saved["_plan_request"](self, info, el, refused)), self.cm
        if move is not None and move["fate"] in FATE:
            when = f" at t={move['at']:.0f}s" if move["at"] is not None else ""
            request[2] += f"\nYour last ACT ({move['cmd'][:160] or 'none'}) {FATE[move['fate']]}{when}."
        return tuple(request)

    def _warnings(self, refused, skey):
        self.cm_quiet = idle(self)                    # waiting on purpose is not "the same input 4 times"
        try:
            return saved["_warnings"](self, refused, skey)
        finally:
            self.cm_quiet = False

    def _looping(self):
        return not self.cm_quiet and saved["_looping"](self)

    def _log_text(self, n):
        rows = []
        for e in list(self.log)[-n:]:
            seen = "not seen yet" if e["change"] is None else f"{100 * e['change']:.1f}%"
            rows.append(f"  t={e['t']:.0f}s [{e.get('who', 'player')}]: {e['cmd'][:90]} -> screen change while it ran: {seen}")
        return "\n".join(rows) if rows else "  (none yet)"

    def _send(self, ops, W, H, el, skey):
        action, move = saved["_send"](self, ops, W, H, el, skey), self.cm
        entry = self.log[-1]
        entry["who"] = WHO.get(self.mode, "player")
        entry["idle"] = self.mode == "act" and bool(ops) and all(o["op"] == "wait" for o in ops)
        if entry["idle"]:
            entry["key"] = entry["ops"] = None        # neither "did nothing here" nor a program worth repeating
            self.frozen = 0                           # nor a stuck screen
        if self.mode == "act" and offer and move is offer[0]:
            offer.clear()
            move["tries"] += 1
            part = share_played(move["ops"], ops)
            if part > 0:
                move.update(fate="played" if part == 1 else "partly", at=el, best=part)
                entry["who"] = "coach's move" if part == 1 else "part of the coach's move"
                # never "did nothing here" (that check misses small changes), nor replayed when the player has no answer
                entry["key"] = entry["ops"] = None
                if move["turns"] and action.tool == "sequence":
                    entry["commit"] = self.last_prog_s       # nothing else is urgent: let a long chain run to its end
            elif move["tries"] >= TRIES:
                move["fate"] = "missed"
        return action

    for name in METHODS:
        setattr(agent, name, locals()[name])
    ns.update(SYSTEM_ACT=act_prompt, SYSTEM_PLAN=plan_prompt, parse_program=parse_program)

    def undo():
        for name, method in saved.items():
            setattr(agent, name, method)
        ns.update(old)

    return undo
