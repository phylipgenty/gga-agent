"""Experiment: free a player that pushes against a wall, and start controllers the coach forgot to label.

1. Stuck = the same movement keys have been held for STUCK_S and neither the scene nor the player moved. The patch then steps
   sideways, on the next occasion to the other side, then back; after three failed tries it leaves the game alone for REST_S.
   It judges by the baseline's own motion tracker, whoever plays (actor or controller), never in turns mode or on a menu.
   When it cannot tell whether something moved, it does nothing.
2. The baseline silently ignores a controller whose reply has no "CODE:" line. The patch adds the missing line.

    from patches import unstuck
    undo = unstuck.apply(globals())             # in the baseline notebook, before the agent is created
    undo = unstuck.apply(globals(), act=False)  # only count the time spent stuck; the agent plays as before
    unstuck.report()                            # what was counted since the last apply()
"""
from __future__ import annotations

import re

STUCK_S = 1.2       # keys held this long without any movement = stuck
STEP_MS = 600       # length of one escape step
TRIES = 3           # sideways, other side, back
AGAIN_S = 3.0       # stuck again this soon after an escape: the escape failed
FREED = 150.0       # ... or within REST_S, having gone less far than this (0-999 grid)
REST_S = 10.0       # pause after TRIES failures
SLOW_S = 1.6        # slow scrolling is looked for over up to this long
MOVED = 12.0        # a drift this large (0-999 grid) is movement
FAR = 150.0         # a scene that scrolled this far in all while keys were held: the camera follows
WALKED = 40.0       # an object that went this far the way the keys point may be the player
UNCLEAR = 0.03      # more of the view changed than this without a measured scroll: cannot tell
QUIET = 0.001       # with the player unknown, less of the view than this may change
METHODS = ("_new_game", "_ctl_step", "_ctl_advice", "_send", "_log_text", "_plan_request")
SETS = ({(-1, 0): "a", (1, 0): "d", (0, -1): "w", (0, 1): "s"},
        {(-1, 0): "ArrowLeft", (1, 0): "ArrowRight", (0, -1): "ArrowUp", (0, 1): "ArrowDown"})
GAMES: list[dict] = []      # one record per game, for report()


def report(games=None) -> dict:
    """Totals over the games played; stuck_share is the share of the time with movement keys held."""
    games = [g for g in (GAMES if games is None else games) if g["seconds"] > 5]
    total = {k: round(sum(g[k] for g in games), 1) for k in ("seconds", "held", "stuck", "escapes", "failed", "unlabelled")}
    return {"games": len(games), **total, "stuck_s_per_min": round(60 * total["stuck"] / total["seconds"], 2) if games else None,
            "stuck_share": round(total["stuck"] / total["held"], 3) if total["held"] else None}


def direction(keys) -> tuple[int, int]:
    """Direction of the movement keys among keys (y down); (0, 0) for none or opposite ones."""
    held = {str(k).lower() for k in keys}
    hits = {d for names in SETS for d, name in names.items() if name.lower() in held}
    return sum(d[0] for d in hits), sum(d[1] for d in hits)


def held_between(steps: list[dict], start: float, end: float) -> tuple[tuple[int, int], list[str]]:
    """The one direction a program held for at least 80% of [start, end] (seconds since it began), and its keys."""
    at, spans = 0.0, {}
    for step in steps:
        until = at + step.get("duration_ms", 0) / 1000
        d = direction(step.get("keys") or ())
        overlap = min(until, end) - max(at, start)
        if d != (0, 0) and overlap > 0:
            seconds, _ = spans.get(d, (0.0, None))
            spans[d] = (seconds + overlap, list(step["keys"]))
        at = until
    d, (seconds, keys) = max(spans.items(), key=lambda s: s[1][0], default=((0, 0), (0.0, [])))
    return (d, keys) if end > start and seconds >= 0.8 * (end - start) else ((0, 0), [])


def escape_keys(d: tuple[int, int], keys: list[str], attempt: int, side: int) -> list[str]:
    """Keys of the escape step: sideways, the other side, back; from the same key set (WASD or arrows) as was held."""
    x, y = d
    if attempt < 2:
        turn = side if attempt == 0 else -side
        x, y = -y * turn, x * turn
    else:
        x, y = -x, -y
    names = SETS[any(str(k).lower().startswith("arrow") for k in keys)]
    return [names[p] for p in ((x, 0), (0, y)) if p != (0, 0)]


def label_code(out: str) -> str:
    """The coach's reply with the CODE: line it forgot, if it holds a controller."""
    at = out.find("def control(")
    if at < 0 or re.search(r"(?im)^[ \t*#]*CODE[ \t*]*:", out):
        return out
    fences = [m.start() for m in re.finditer("```", out[:at])]
    at = fences[-1] if len(fences) % 2 else out.rfind("\n", 0, at) + 1
    return out[:at] + "\nCODE:\n" + out[at:]


class Watch:
    """Follows one game and decides when the player is stuck."""

    def __init__(self, scene_shift):
        self.scene_shift = scene_shift              # the baseline's ctl_scene_shift(view before, view now)
        self.far, self.far_t, self.far_d = None, 0.0, None      # an older view, taken while the same keys were held
        self.count = {"seconds": 0.0, "held": 0.0, "stuck": 0.0, "escapes": 0, "failed": 0, "unlabelled": 0}
        self.t = None
        self.entry, self.began = None, 0.0          # the program that has been running, and since when
        self.responsive = False                     # movement was seen since the last change of screen
        self.scrolls = False                        # and the camera follows the player
        self.net = [0.0, 0.0]                       # how far the scene has scrolled while keys were held
        self.busy = 0.0                             # largest share of the view that changed while the scene scrolled
        self.until = self.ended = self.rest = -1e9  # end of the running escape / of the last one / of the pause
        self.attempt, self.side, self.travel, self.place = 0, 1, 0.0, None
        self.told = ""
        self.clear()

    def clear(self):
        self.d, self.keys, self.held, self.counted, self.looks = (0, 0), [], 0.0, 0.0, 0
        self.drift, self.view, self.spot = [0.0, 0.0], None, None

    def look(self, tracker, el: float, entry, scene_change: bool, ignore: bool) -> bool:
        """After each observation; entry is the program that starts now. True = the player is stuck."""
        last, self.t = self.t, el
        ran, since = self.entry, self.began
        if entry is not self.entry:
            self.entry, self.began = entry, el
        dt = 0.0 if last is None else el - last
        if not 0 < dt < 2:
            self.clear()
            return False
        self.count["seconds"] += dt
        place = self.player(tracker)
        for a, b in [(tracker.shift[0], 0), (tracker.shift[1], 0), *(zip(place, self.place) if place and self.place else ())]:
            self.travel += abs(a - b)
        self.place = place
        d, keys = held_between(ran["held"], last - since, el - since) if ran and ran.get("held") else ((0, 0), [])
        if scene_change:
            self.responsive, self.scrolls, self.busy, self.net = False, False, 0.0, [0.0, 0.0]
        if scene_change or ignore or d != self.far_d or last - self.far_t >= SLOW_S:
            self.far, self.far_t, self.far_d = tracker.prev, last, d
        if scene_change or ignore or d == (0, 0):
            self.clear()
            return False
        self.count["held"] += dt
        if d != self.d:
            self.clear()
            self.d, self.keys, self.view = d, keys, tracker.prev
            self.spot = self.player(tracker)
        self.held += dt
        self.looks += 1
        moved = self.moved(tracker)
        if moved:
            if moved == "yes":
                self.responsive, self.far, self.far_t = True, tracker.view, el
            self.clear()
            return False
        if last < self.until and self.responsive:   # an escape step that moved nothing is stuck time too
            self.count["stuck"] += self.held - self.counted
            self.counted = self.held
        if not self.responsive or self.held < STUCK_S or self.walker(tracker):
            return False
        self.count["stuck"] += self.held - self.counted
        self.counted = self.held
        return True

    @staticmethod
    def player(tracker):
        track = tracker.me_track()
        return (track["x"], track["y"]) if track is not None else None

    def along(self, x: float, y: float) -> tuple[float, float]:
        """A movement's part along the held keys, and the size of its part across them."""
        dx, dy = self.d
        size = (dx * dx + dy * dy) ** 0.5
        return (x * dx + y * dy) / size, abs(x * dy - y * dx) / size

    def walker(self, tracker) -> bool:
        """Has any object on screen been moving the way the keys point ever since they were pressed?"""
        for track in tracker.tracks:
            steps = [self.along(h[2], h[3]) for h in list(track["hist"])[-self.looks:]]
            if track["seen"] == tracker.t and len(steps) >= 0.7 * min(self.looks, 24):      # it keeps 24
                on_its_way = sum(along >= 3 and along > across for along, across in steps)
                if sum(along for along, _ in steps) >= WALKED and on_its_way >= 0.8 * len(steps):
                    return True             # perhaps the player, at a place where the camera has stopped following
        return False

    def slow(self, tracker) -> tuple[float, float]:
        """The scene's shift since the older view: scrolling too slow to be seen between two observations."""
        if self.far is None or self.far.shape != tracker.view.shape or tracker.t - self.far_t < 0.5:
            return 0.0, 0.0
        x, y, strength = self.scene_shift(self.far, tracker.view)
        height, width = tracker.view.shape[:2]
        return (x * 1000 / width, y * 1000 / height) if strength > 0 else (0.0, 0.0)

    def moved(self, tracker) -> str:
        """'yes', 'unclear' or '' (nothing moved) since the keys were pressed."""
        gx, gy, strength = tracker.shift
        self.drift[0] += gx
        self.drift[1] += gy
        drift = self.drift if max(map(abs, self.drift)) >= MOVED else self.slow(tracker)
        if max(map(abs, drift)) >= MOVED:
            along, across = self.along(*drift)
            self.net = [self.net[0] + drift[0], self.net[1] + drift[1]]
            # The camera follows the player if the scene goes against the keys, or far in any direction (a car or a
            # tank drives where it faces). A shaking screen goes nowhere.
            if along < 0 and -along > across or max(map(abs, self.net)) >= FAR:
                self.scrolls = True
                if (gx or gy) and tracker.prev is not None and tracker.prev.shape == tracker.view.shape:
                    self.busy = max(self.busy, float((abs(tracker.view - tracker.prev).max(-1) > 30).mean()))
            return "yes"
        view, before = tracker.view, tracker.prev
        if strength <= 0 or before is None or before.shape != view.shape or self.view is None or self.view.shape != view.shape:
            return "unclear"
        if not (gx or gy) and (abs(view - before).max(-1) > 30).mean() > max(UNCLEAR, min(0.1, 0.3 * self.busy)):
            return "unclear"
        if tracker.follow or self.scrolls:          # the camera follows the player, and the scene stood still
            return ""
        spot = self.player(tracker)
        if spot and self.spot:
            return "yes" if max(abs(spot[0] - self.spot[0]), abs(spot[1] - self.spot[1])) >= MOVED else ""
        return "unclear" if (abs(view - self.view).max(-1) > 30).mean() > QUIET else ""

    def escape(self, el: float) -> list[str] | None:
        """Keys for an escape step that starts now, or None while pausing."""
        if el < self.rest:
            return None
        since = el - self.ended
        if since <= AGAIN_S or since <= REST_S and self.travel < FREED:
            self.attempt += 1
            self.count["failed"] += 1
        else:
            self.attempt, self.side = 0, -self.side
        if self.attempt >= TRIES:
            self.attempt, self.rest, self.ended = 0, el + REST_S, -1e9
            self.told = f"t={el:.0f}s: holding {'+'.join(self.keys)} moved nothing, and stepping sideways and back did not help."
            return None
        keys = escape_keys(self.d, self.keys, self.attempt, self.side)
        self.count["escapes"] += 1
        self.told = f"t={el:.0f}s: holding {'+'.join(self.keys)} moved nothing for {self.held:.1f} s, so {'+'.join(keys)} was pressed."
        self.travel = 0.0
        self.ended = self.until = el + STEP_MS / 1000 + 0.2     # it starts at the next observation
        return keys


def apply(ns: dict, act: bool = True):
    """Patch the baseline's agent in its notebook namespace; returns a function that takes the patch off."""
    agent, scene_shift = ns["QwenAgent"], ns["ctl_scene_shift"]
    reads_menu, big_change, action_class = ns["coach_reads_menu"], ns["BIG_CHANGE"], ns["Action"]
    saved = {name: getattr(agent, name) for name in METHODS}      # first: if anything is missing, nothing is patched
    GAMES.clear()

    def _new_game(self):
        saved["_new_game"](self)
        self.watch, self.stuck = Watch(scene_shift), False
        GAMES.append(self.watch.count)
        tracker, update = self.ctl_track, self.ctl_track.update

        def watched(view, t, cmd=None, scene_change=False):
            update(view, t, cmd, scene_change=scene_change)
            self.stuck = False
            ignore = self.turn_hold or reads_menu(self.notes)
            if self.watch.look(tracker, t, self.run_entry, scene_change, ignore) and act and t >= self.watch.until:
                self.stuck = t >= self.watch.rest
                if self.stuck:
                    self.commit_until = min(self.commit_until, t)     # do not wait for a program that pushes a wall

        tracker.update = watched

    def free(self, W, H, el, skey):
        """Send an escape step; None if the pause has begun."""
        self.stuck = False
        keys = self.watch.escape(el)
        if keys is None:
            return None
        mode, self.mode = self.mode, "unstuck"
        action = send(self, ns["parse_program"](f"hold {'+'.join(keys)} {STEP_MS}"), W, H, el, skey)
        self.log[-1].update(who="automatic unstick", key=None, ops=None)
        self.mode, self.frozen = mode, 0
        if self.ctl is not None:
            self.ctl.last, self.ctl.still = "", 0                 # the controller's own keys must be pressed again
        return action

    def send(self, ops, W, H, el, skey):
        action = saved["_send"](self, ops, W, H, el, skey)
        self.log[-1]["held"] = (action.params or {}).get("steps") if action.tool == "sequence" else None
        return action

    def _ctl_step(self, frame, el, delta, refused, W, H, skey):
        if delta <= big_change and not refused:
            if self.stuck:
                action = free(self, W, H, el, skey)
                if action is not None:
                    return action, 0.0
            elif el < self.watch.until - 0.05:
                self.last_action = "[unstuck] (commit)"
                return action_class("skip"), 0.0
        return saved["_ctl_step"](self, frame, el, delta, refused, W, H, skey)

    def _send(self, ops, W, H, el, skey):
        if self.stuck and self.mode in ("act", "repeat"):
            action = free(self, W, H, el, skey)
            if action is not None:
                return action
        return send(self, ops, W, H, el, skey)

    def _ctl_advice(self, out):
        fixed = label_code(out)
        self.watch.count["unlabelled"] += fixed != out
        saved["_ctl_advice"](self, fixed if act else out)

    def _log_text(self, n):
        rows = saved["_log_text"](self, n).split("\n")
        entries = list(self.log)[-n:]
        if len(rows) == len(entries):
            rows = [r + f" [{e['who']}]" if e.get("who") else r for r, e in zip(rows, entries)]
        return "\n".join(rows)

    def _plan_request(self, info, el, refused):
        request, told = list(saved["_plan_request"](self, info, el, refused)), self.watch.told
        if told:
            request[2] += f"\nAutomatic unstick at {told} Something blocks that way: plan a route around it."
            self.watch.told = ""
        return tuple(request)

    for name in METHODS:
        setattr(agent, name, locals()[name])

    def undo():
        for name, method in saved.items():
            setattr(agent, name, method)

    return undo
