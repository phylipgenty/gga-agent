"""Experiment: tell the agent the truth about whether its inputs changed the screen.

The baseline shrinks the screen to 96 x 54 grey pixels and averages the difference; below 0.004 "nothing changed".
One Sokoban step is about 0.00007, so working inputs are reported as "not working". It also remembers "this input did
nothing" under a screen fingerprint so coarse that a whole Sokoban level shares one: a single bump into a wall
blames that key everywhere in the level.

With the patch on, the screen changed if at least MIN_SHARE of its pixels clearly changed colour at 480 px wide:
1. The frozen-screen counter, the "same input 4 times" warning and the "did nothing" memory use that.
2. The "did nothing" memory is emptied as soon as the screen changes.
3. The recent-inputs log shows the share of pixels that changed, or "none".
Scene changes, turns mode and coach-written controllers keep the baseline's own measure.

    from patches import feedback
    undo = feedback.apply(globals())      # in the baseline notebook, before the agent is created
"""
from __future__ import annotations

import io

from PIL import Image, ImageChops

WIDTH = 480           # compare at this width
COLOUR = 40           # a pixel changed when a channel moved by more than this (0-255); JPEG noise stays below
MIN_SHARE = 0.00026   # 38 of 480 x 300 pixels: above a ticking clock (20) or a sprite turning round (31), below real events (45+)
METHODS = ("_step", "_looping", "_log_text")


def view(jpeg: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(jpeg))
    size = (WIDTH, max(1, round(image.height * WIDTH / image.width)))
    image.draft("RGB", size)                      # decode at a smaller scale, never below this size: faster
    return image.convert("RGB").resize(size, Image.BOX)


def changed_share(a: Image.Image, b: Image.Image) -> float:
    """Share of pixels that clearly changed between two views."""
    if a.size != b.size:
        return 1.0
    red, green, blue = ImageChops.difference(a, b).split()
    largest = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    return sum(largest.histogram()[COLOUR + 1:]) / (a.width * a.height)


def apply(ns: dict):
    """Patch the baseline's agent in its notebook namespace; returns a function that takes the patch off."""
    agent, eps, jpeg_of = ns["QwenAgent"], ns["FROZEN_EPS"], ns["_jpeg_of"]
    saved = {name: getattr(agent, name) for name in METHODS}      # first: if one is missing, nothing is patched

    def look(self, obs):
        """Compare with the previous screen, before the baseline's step uses the answer."""
        old = getattr(self, "fb_view", None)                      # (jpeg, view) of the previous screen
        before, now = old and old[1], view(obs.image)
        self.fb_view = obs.image, now
        if before is None or self.prev_small is None:
            return
        share = changed_share(before, now)
        recent = [jpeg_of(f) for f in getattr(obs, "frames", None) or []]
        if len(recent) >= 2 and recent[0] and recent[-1]:         # something that moved and came back
            first, last = (before if j == old[0] else now if j == obs.image else view(j) for j in (recent[0], recent[-1]))
            share = max(share, changed_share(first, last))
        ran = self.run_entry
        if ran is not None:
            ran["share"] = max(ran.get("share", 0.0), share)
        if share >= MIN_SHARE:
            # the baseline keeps the larger of this and its own measure, and tests both against FROZEN_EPS
            self.win_active = max(self.win_active, eps)
            if ran is not None:
                ran["active"] = max(ran["active"], eps)
            self.noop.clear()

    def _step(self, obs, tools):
        try:
            look(self, obs)
        except Exception as exc:                                  # then the baseline's own measure is used
            print("feedback patch error:", repr(exc)[:200])
        return saved["_step"](self, obs, tools)

    def _looping(self):
        return saved["_looping"](self) and all(e.get("share", 0.0) < MIN_SHARE for e in list(self.log)[-4:])

    def _log_text(self, n):
        rows = []
        for e in list(self.log)[-n:]:
            share = e.get("share")
            seen = ("not seen yet" if share is None else "none" if share < MIN_SHARE
                    else f"{max(0.1, 100 * share):.1f}% of the pixels")
            rows.append(f"  t={e['t']:.0f}s: {e['cmd'][:90]} -> screen change while it ran: {seen}")
        return "\n".join(rows) if rows else "  (none yet)"

    agent._step, agent._looping, agent._log_text = _step, _looping, _log_text

    def undo():
        for name, method in saved.items():
            setattr(agent, name, method)

    return undo
