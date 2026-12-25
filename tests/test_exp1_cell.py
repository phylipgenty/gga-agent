"""The model wait in the experiment notebook cells (eval/test_set/cells/), on a simulated clock."""
import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

CELLS = Path(__file__).resolve().parents[1] / "eval" / "test_set" / "cells"
# seconds at which each part finished loading in the failed run of 17 Dec 2026 (GGA Eval, version 4)
SLOW = [12, 80, 143, 208, 276, 347, 418, 502, 595, 687, 779, 871, 961, 1042, 1063, 1140, 1215, 1288, 1360, 1428, 1498,
        1565, 1635, 1705, 1773, 1840, 1906, 1971, 2038, 2099, 2161, 2223]


def wait(tmp_path, finished, total=38, ready_after=30, starts=130):
    """Run load_model against a server that finishes its parts at these times; returns the notebook clock at the end."""
    log, clock = tmp_path / "serve.log", SimpleNamespace(now=115.0)

    class Manager:
        state = "starting"

        def wait_until(self, deadline_s):
            clock.now = max(clock.now, deadline_s)
            t = clock.now - starts
            if t >= 0:
                bars = [f"shards: 1% Completed | {k}/{total} [00:00<00:00]" for k in range(sum(f <= t for f in finished) + 1)]
                if len(finished) == total and t >= finished[-1]:
                    bars.append("shards: 0% Completed | 0/2 [00:00<?, ?it/s]")      # the drafter comes last
                log.write_text("\r".join(bars))
            return len(finished) == total and t >= finished[-1] + ready_after

    source = (CELLS / "exp1_turns.py").read_text(encoding="utf-8")
    function = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "load_model")
    ns = {"re": re, "Path": Path, "time": SimpleNamespace(time=lambda: clock.now), "MANAGER": Manager(), "LOG": str(log),
          "NOTEBOOK_START_TIME": 0.0, "show_log_tail": lambda: None}
    exec(ast.get_source_segment(source, function), ns)
    try:
        ns["load_model"]()
    except RuntimeError as exc:
        return clock.now, str(exc)
    return clock.now, None


def even(seconds):
    return [seconds * (k + 1) / 38 for k in range(38)]


def test_the_failed_run_stops_within_minutes(tmp_path):
    at, error = wait(tmp_path, SLOW)
    assert "SLOW DISK" in error and at < 8 * 60


@pytest.mark.parametrize("load_s", [257, 353, 668, 1200])
def test_normal_loads_are_not_stopped(tmp_path, load_s):
    at, error = wait(tmp_path, even(load_s))
    assert error is None and at >= load_s


def test_a_stalled_disk_stops(tmp_path):
    assert "SLOW DISK" in wait(tmp_path, [5, 10])[1]


def test_a_silent_server_stops_at_the_limit(tmp_path):
    at, error = wait(tmp_path, [], starts=10**9)
    assert "not ready" in error and at < 41 * 60


def test_every_cell_waits_the_same_way():
    def load_model(path):
        source = path.read_text(encoding="utf-8")
        return next(ast.get_source_segment(source, n) for n in ast.parse(source).body
                    if isinstance(n, ast.FunctionDef) and n.name == "load_model")

    assert len({load_model(p) for p in CELLS.glob("exp*.py")}) == 1
