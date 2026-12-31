"""The feedback patch (eval/test_set/patches/feedback.py), on a small stand-in for the baseline notebook's agent."""
import io
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval" / "test_set"))
from patches import feedback  # noqa: E402

EPS = 0.004


def screen(x=0, size=40, colour=(60, 130, 255)):
    """A 1280 x 800 screen with one square, as the harness sends it."""
    image = Image.new("RGB", (1280, 800), (40, 30, 25))
    image.paste(colour, (400 + x, 400, 400 + x + size, 400 + size))
    out = io.BytesIO()
    image.save(out, "JPEG", quality=85)
    return out.getvalue()


def observe(jpeg, frames=()):
    return SimpleNamespace(image=jpeg, frames=[(0.0, f) for f in frames])


@pytest.fixture
def ns():
    class QwenAgent:
        def __init__(self):
            self.prev_small, self.win_active, self.frozen, self.noop = None, 0.0, 0, {"level": {"tap a"}}
            self.run_entry = {"t": 1.0, "cmd": "tap d", "change": 0.0, "active": 0.0}
            self.log = deque([self.run_entry], maxlen=8)

        def _step(self, obs, tools):                # the baseline's own measure sees nothing here
            self.prev_small = "seen"
            self.frozen = self.frozen + 1 if self.win_active < EPS else 0
            self.win_active = 0.0

        def _looping(self):
            return True

        def _log_text(self, n):
            return "baseline"

    return {"QwenAgent": QwenAgent, "FROZEN_EPS": EPS, "_jpeg_of": lambda f: f[1]}


def play(ns, *observations):
    feedback.apply(ns)
    agent = ns["QwenAgent"]()
    for obs in observations:
        agent._step(obs, [])
    return agent


def test_a_small_step_counts_as_change(ns):
    agent = play(ns, observe(screen()), observe(screen(40)))
    assert agent.frozen == 0 and agent.run_entry["active"] >= EPS
    assert not agent.noop and not agent._looping()
    assert agent._log_text(4).endswith("0.3% of the pixels")


def test_a_still_screen_is_still_reported(ns):
    agent = play(ns, *[observe(screen())] * 4)
    assert agent.frozen == 4 and agent.run_entry["active"] == 0.0
    assert agent.noop and agent._looping()
    assert agent._log_text(4).endswith("none")


def test_a_ticking_clock_is_not_change(ns):
    agent = play(ns, observe(screen(size=10)), observe(screen(size=10, colour=(40, 30, 25))))
    assert agent.frozen == 2


def test_motion_that_came_back_counts(ns):
    agent = play(ns, observe(screen()), observe(screen(), frames=(screen(80), screen())))
    assert agent.frozen == 0


def test_a_bad_picture_leaves_the_baseline_running(ns, capsys):
    agent = play(ns, observe(b"not a jpeg"))
    assert agent.frozen == 1 and "feedback patch error" in capsys.readouterr().out


def test_undo_and_a_changed_baseline(ns):
    before = dict(vars(ns["QwenAgent"]))
    feedback.apply(ns)()
    assert dict(vars(ns["QwenAgent"])) == before
    del ns["QwenAgent"]._looping
    with pytest.raises(AttributeError):
        feedback.apply(ns)
    assert ns["QwenAgent"]._step is before["_step"]
