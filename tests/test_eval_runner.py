"""The Kaggle evaluation runner's bookkeeping (eval/test_set/gga_eval/runner.py); the gateway itself is not run here."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval" / "test_set"))
from gga_eval import runner  # noqa: E402


@pytest.fixture(autouse=True)
def pack(tmp_path, monkeypatch):
    (tmp_path / "sets.json").write_text(json.dumps(
        {"dev": ["sokoban", "froggit", "space_huggers", "bounce_back", "g2048"], "heldout": ["jumpman"]}))
    monkeypatch.setattr(runner, "PACK", tmp_path)


def row(game, score, repeat=0, status="ok", speed=1.0, cut=None):
    return {"game_id": game, "normalized_score": score, "repeat": repeat, "status": status, "speed": speed,
            "cut_short_at_s": cut, "cpus": 4}


def test_select():
    assert runner.select("smoke") == list(runner.SMOKE)
    assert runner.select("all")[-1] == "jumpman"
    assert runner.select(["g2048"]) == ["g2048"]
    with pytest.raises(ValueError, match="unknown games"):
        runner.select(["nope"])


def test_missing_games_count_as_zero():
    s = runner.summarize([row("a", 1.0), row("a", 0.5, repeat=1), row("b", 0.5, repeat=1)], ["a", "b"], 2, [], [])
    assert (s["repeat_means"], s["mean"], s["missing"]) == ([0.5, 0.5], 0.5, 1)


def test_problem_games_are_named():
    s = runner.summarize([row("a", 0, status="error: x"), row("b", 0, speed=0.5), row("c", 0, speed=None)],
                         ["a", "b", "c"], 1, [], [])
    assert (s["not_ok"], s["slow"], s["speed_unknown"]) == (["a"], ["b"], 1)


def test_slow_games_get_time_to_finish_and_cut_ones_are_named():
    reserve = 30                                   # the harness stops this long before the allowance ends
    for minutes in (1, 5, 10):
        assert (minutes * 60 + runner.slack_s(minutes) - reserve) * runner.MIN_SPEED >= minutes * 60
    assert runner.summarize([row("a", 0, cut=150.0), row("b", 0)], ["a", "b"], 1, [], [])["cut_short"] == ["a"]


def test_model_calls_are_timed_and_errors_still_raise():
    class Manager:
        def generate(self, system, images, text, prefill, max_new, mode, budget=None):
            if text == "bad":
                raise RuntimeError("model down")
            return mode

    manager, calls = Manager(), []
    runner.time_model(manager, calls)
    assert manager.generate("s", [1, 2], "t", "", 10, "line") == "line"
    with pytest.raises(RuntimeError):
        manager.generate("s", None, "bad", "", 10, mode="plan")
    assert [(c["mode"], c["images"], c["ok"]) for c in calls] == [("line", 2, True), ("plan", 0, False)]
    assert runner.summarize([], ["a"], 1, calls, [])["model_call_errors"] == 1


def test_recorder_keeps_dev_games_only_and_never_breaks_the_agent(tmp_path):
    import io
    from types import SimpleNamespace

    from PIL import Image
    from gga_eval.recorder import Recorder

    buffer = io.BytesIO()
    Image.new("RGB", (1600, 1000)).save(buffer, "JPEG")

    class Agent:
        plan = "a"

        def step(self, obs, tools):
            return SimpleNamespace(tool="skip", params={})

    def obs(t, brief, last=None):
        return SimpleNamespace(elapsed_s=t, info={"description": brief}, last_action=last, image=buffer.getvalue())

    agent = Agent()
    recorder = Recorder(tmp_path / "r", {"dev brief": "froggit"}, probe=lambda a: {"plan": a.plan})
    recorder.wrap(agent)
    for o in (obs(0.2, "dev brief"), obs(0.4, "dev brief", {"ok": False, "error": "bad key"}), obs(11, "dev brief"),
              obs(0.2, "held-out brief"), obs(0.2, "held-out brief"), obs(0.1, "dev brief")):
        assert agent.step(o, []).tool == "skip"
    recorder.probe = lambda a: 1 / 0
    assert agent.step(obs(0.3, "dev brief"), []).tool == "skip"
    recorder.close()
    lines = [json.loads(x) for x in (tmp_path / "r" / "froggit-0.jsonl").read_text().splitlines()]
    assert [x.get("plan") for x in lines] == ["a", None, None] and lines[1]["refused"] == "bad key"
    assert sorted(p.relative_to(tmp_path / "r").as_posix() for p in (tmp_path / "r").rglob("*.*")) == [
        "froggit-0.jsonl", "froggit-0/0000.jpg", "froggit-0/0011.jpg", "froggit-1.jsonl", "froggit-1/0000.jpg"]
    assert "ZeroDivisionError" in recorder.error


def test_set_means():
    s = runner.summarize([row("g2048", 0.5), row("jumpman", 1.0)], ["g2048", "sokoban", "jumpman"], 1, [], [])
    assert s["set_means"] == {"dev": 0.25, "heldout": 1.0}
