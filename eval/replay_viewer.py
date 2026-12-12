"""Inspect step-by-step screenshots, latency, coach notes, and refused actions from a run."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def load_steps(steps_path: Path) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for line in steps_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            steps.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return steps


def summarize_episode(episode_dir: Path, *, show_refusals: bool = True, max_rows: int = 25) -> dict[str, Any]:
    steps_path = episode_dir / "steps.jsonl"
    if not steps_path.is_file():
        raise FileNotFoundError(f"No steps.jsonl found in {episode_dir}")

    steps = load_steps(steps_path)
    frames_dir = episode_dir / "frames"

    agent_latencies = [
        float(s["timings_s"]["agent"]) * 1000.0
        for s in steps
        if isinstance(s.get("timings_s"), dict) and s["timings_s"].get("agent") is not None
    ]
    refusals = [s for s in steps if s.get("ok") is False]
    skips = [s for s in steps if s.get("tool") == "skip"]
    fast_skips = [s for s in steps if (s.get("meta") or {}).get("fast_skip")]

    summary = {
        "episode_dir": str(episode_dir),
        "total_steps": len(steps),
        "skip_steps": len(skips),
        "fast_skip_steps": len(fast_skips),
        "refused_steps": len(refusals),
        "frames_saved": len(list(frames_dir.glob("*.jpg"))) if frames_dir.is_dir() else 0,
        "agent_latency_ms_median": round(statistics.median(agent_latencies), 2) if agent_latencies else None,
        "agent_latency_ms_max": round(max(agent_latencies), 2) if agent_latencies else None,
    }

    print(json.dumps(summary, indent=2))
    if show_refusals and refusals:
        print(f"\nRefused actions (showing up to {max_rows} of {len(refusals)}):")
        for rec in refusals[:max_rows]:
            frame_file = frames_dir / f"{int(rec.get('step', 0)):04d}.jpg"
            frame_hint = f" frame={frame_file}" if frame_file.is_file() else ""
            print(
                f"  step={rec.get('step')} t={rec.get('elapsed_s')}s "
                f"tool={rec.get('tool')} error={rec.get('error')!r}{frame_hint}"
            )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a GGA episode directory (steps.jsonl + frames).")
    parser.add_argument("episode_dir", type=Path, help="Path to runs/<stamp>/<game> directory")
    parser.add_argument("--step", type=int, default=None, help="Print full JSON details for a single step")
    parser.add_argument("--max-rows", type=int, default=25, help="Max refused actions to display")
    args = parser.parse_args()

    if args.step is not None:
        steps = load_steps(args.episode_dir / "steps.jsonl")
        match = next((s for s in steps if s.get("step") == args.step), None)
        if match is None:
            raise SystemExit(f"Step {args.step} not found.")
        print(json.dumps(match, indent=2))
        return

    summarize_episode(args.episode_dir, max_rows=args.max_rows)


if __name__ == "__main__":
    main()
