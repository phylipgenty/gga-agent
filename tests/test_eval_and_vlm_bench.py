"""Tests for local gga.state.Reader instrumentation and end-to-end mock VLM benchmark."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.score_readers.gga_readers import LOCAL_GGA_READERS
from eval.vlm_benchmark import run_benchmark
from gga.spec import ASSETS
from gga.state import READER, instrument


def test_local_score_readers_instrument_pinned_assets_cleanly() -> None:
    assert set(LOCAL_GGA_READERS) == {"off_line", "blarglike", "asteroid_capitalist"}
    for game_id, reader in LOCAL_GGA_READERS.items():
        patched = instrument(reader, ASSETS)
        assert len(patched) == len(reader.hooks), f"{game_id} failed hook count"
        for payload in patched.values():
            assert READER.encode("utf-8") in payload, f"{game_id} missing {READER} injection"


def test_vlm_benchmark_end_to_end_zero_refusals_and_controller_takeover() -> None:
    res = run_benchmark(steps=20, actor_latency_ms=10.0, coach_latency_ms=15.0, emit_controller=True)
    assert res["refusals"] == 0
    assert res["coach_http_calls"] >= 1
    assert res["controller_installed"] is True
    assert res["controller_steps"] >= 1
    assert res["fast_skip_count"] >= 1
    assert res["fast_skip_max_ms"] is not None
    assert res["fast_skip_max_ms"] < 15.0


def test_vlm_benchmark_actor_direct_vlm_path_without_controller() -> None:
    res = run_benchmark(steps=12, actor_latency_ms=10.0, coach_latency_ms=15.0, emit_controller=False)
    assert res["refusals"] == 0
    assert res["actor_http_calls"] >= 1
    assert res["llm_steps"] >= 1
    assert res["fast_skip_count"] >= 1
