"""Run gga_team Agent across local test games with optional local scoring and video capture."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_eval_config(path: Path) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "agent_path": "src/gga_team/agent.py",
        "kaggle_data_dir": "kaggle_data",
        "practice_pack_dir": None,
        "as_hidden": False,
        "output_dir": "runs/local_eval",
        "headless": True,
        "minutes": 1.0,
        "decision_limit_s": 90.0,
        "game_wall_timeout_s": 240.0,
        "games": ["off_line", "blarglike", "asteroid_capitalist", "cavebots"],
        "seeds": [42],
    }
    if not path.is_file():
        return defaults
    try:
        import yaml  # type: ignore[import-untyped]

        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            defaults.update(loaded)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Could not parse {path}: {exc}; using defaults", file=sys.stderr)
    return defaults


def run_single_game(
    *,
    game_id: str,
    seed: int,
    agent_path: Path,
    kaggle_data_dir: Path,
    minutes: float | None,
    headless: bool,
    decision_limit_s: float,
    wall_timeout_s: float,
    scored: bool = True,
    as_hidden: bool = False,
    practice_pack_dir: Path | None = None,
    video_dir: Path | None = None,
) -> dict[str, Any]:
    """Run one game via `gga.game` (with optional practice pack, hidden mode, and local scoring)."""
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    extra_paths = [
        str(kaggle_data_dir.resolve()),
        str((REPO_ROOT / "src").resolve()),
        str(REPO_ROOT.resolve()),
    ]
    env["PYTHONPATH"] = os.pathsep.join(extra_paths + ([existing_pp] if existing_pp else []))
    env["GGA_SEED"] = str(seed)
    env["GGA_DECISION_LIMIT_S"] = str(decision_limit_s)
    if headless:
        env["GGA_HEADLESS"] = "1"

    game_argv = [
        "gga.game",
        "--game",
        game_id,
        "--agent",
        str(agent_path.resolve()),
    ]
    if minutes is not None:
        game_argv.extend(["--minutes", str(minutes)])
    if video_dir is not None:
        video_dir.mkdir(parents=True, exist_ok=True)
        game_argv.extend(["--video-dir", str(video_dir.resolve())])

    setup_lines = ["import runpy, signal, sys"]
    if os.name == "nt":
        # Kaggle's gga/agent_worker.py evaluates signal.SIGKILL during teardown even on Windows.
        setup_lines.append("signal.SIGKILL = getattr(signal, 'SIGKILL', signal.SIGTERM)")
    if practice_pack_dir is not None:
        setup_lines.append(
            "from eval.practice_pack import configure_practice_pack; "
            f"configure_practice_pack({str(practice_pack_dir.resolve())!r}, as_hidden={bool(as_hidden)!r})"
        )
    else:
        if scored:
            setup_lines.append("from eval.score_readers import install_local_readers; install_local_readers()")
        if as_hidden:
            setup_lines.append("from eval.practice_pack import apply_hidden_mode; apply_hidden_mode()")
    setup_lines.append(f"sys.argv = {game_argv!r}")
    setup_lines.append("runpy.run_module('gga.game', run_name='__main__')")
    cmd = [sys.executable, "-c", "; ".join(setup_lines)]

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=wall_timeout_s,
        )
        wall_s = round(time.monotonic() - t0, 2)
    except subprocess.TimeoutExpired:
        return {
            "game": game_id,
            "seed": seed,
            "status": "wall_timeout",
            "wall_s": round(time.monotonic() - t0, 2),
            "steps": 0,
            "action_error_count": 0,
            "score": None,
        }

    record: dict[str, Any] = {
        "game": game_id,
        "seed": seed,
        "returncode": proc.returncode,
        "wall_s": wall_s,
        "status": "error",
        "steps": 0,
        "action_error_count": 0,
        "score": None,
    }
    stdout_lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if stdout_lines:
        try:
            parsed = json.loads(stdout_lines[-1])
            if isinstance(parsed, dict):
                record.update(parsed)
        except json.JSONDecodeError:
            record["raw_stdout"] = stdout_lines[-1][:300]
    if proc.returncode != 0 and proc.stderr:
        record["stderr_tail"] = proc.stderr.strip()[-500:]
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local GGA evaluation suite.")
    parser.add_argument("--config", default="configs/local_eval.yaml", help="Path to local eval YAML")
    parser.add_argument("--agent", default=None, help="Override agent path")
    parser.add_argument("--games", nargs="*", default=None, help="Override game list")
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="Override seed list")
    parser.add_argument("--minutes", type=float, default=None, help="Override episode minutes")
    parser.add_argument("--no-score", action="store_true", help="Disable local score readers")
    parser.add_argument(
        "--as-hidden",
        action="store_true",
        help="Withhold game_id, title, and genre (published=False) to simulate Kaggle private evaluation",
    )
    parser.add_argument(
        "--practice-pack",
        type=Path,
        default=None,
        help="Path to an external GGA practice pack directory (containing games.json and assets/)",
    )
    parser.add_argument("--video", action="store_true", help="Record .webm videos into the run output folder")
    args = parser.parse_args()

    cfg = _load_eval_config(REPO_ROOT / args.config)
    agent_path = REPO_ROOT / (args.agent or cfg["agent_path"])
    kaggle_data_dir = REPO_ROOT / cfg["kaggle_data_dir"]
    pack_cfg = args.practice_pack or (Path(cfg["practice_pack_dir"]) if cfg.get("practice_pack_dir") else None)
    practice_pack_dir = (REPO_ROOT / pack_cfg) if (pack_cfg is not None and not pack_cfg.is_absolute()) else pack_cfg
    as_hidden = bool(args.as_hidden or cfg.get("as_hidden", False) or practice_pack_dir is not None)

    if args.games == ["all"] and practice_pack_dir is not None:
        from eval.practice_pack import list_pack_games

        games = list_pack_games(practice_pack_dir)
    elif args.games:
        games = list(args.games)
    elif practice_pack_dir is not None:
        from eval.practice_pack import list_pack_games

        games = list_pack_games(practice_pack_dir)
    else:
        games = list(cfg["games"])

    seeds = args.seeds or list(cfg["seeds"])
    minutes = args.minutes if args.minutes is not None else cfg.get("minutes")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = REPO_ROOT / cfg["output_dir"] / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for game_id in games:
        for seed in seeds:
            mode_tag = " hidden" if as_hidden else ""
            print(f"[eval] Running game={game_id} seed={seed} minutes={minutes}{mode_tag} ...", flush=True)
            vdir = (out_dir / "videos" / f"{game_id}_s{seed}") if args.video else None
            res = run_single_game(
                game_id=game_id,
                seed=seed,
                agent_path=agent_path,
                kaggle_data_dir=kaggle_data_dir,
                minutes=minutes,
                headless=bool(cfg.get("headless", True)),
                decision_limit_s=float(cfg.get("decision_limit_s", 90.0)),
                wall_timeout_s=float(cfg.get("game_wall_timeout_s", 240.0)),
                scored=not args.no_score,
                as_hidden=as_hidden,
                practice_pack_dir=practice_pack_dir,
                video_dir=vdir,
            )
            results.append(res)
            reading = res.get("reading") or {}
            raw_best = reading.get("best_value", reading.get("value"))
            print(
                f"  -> status={res.get('status')} steps={res.get('steps')} "
                f"refusals={res.get('action_error_count')} score={res.get('score')} "
                f"raw_best={raw_best} wall={res.get('wall_s')}s",
                flush=True,
            )

    scored_vals = [float(r["score"]) for r in results if isinstance(r.get("score"), (int, float))]
    summary = {
        "timestamp": stamp,
        "agent": str(agent_path),
        "scored_mode": not args.no_score,
        "as_hidden": as_hidden,
        "practice_pack": str(practice_pack_dir) if practice_pack_dir is not None else None,
        "total_runs": len(results),
        "ok_runs": sum(1 for r in results if r.get("status") == "ok"),
        "mean_score": round(sum(scored_vals) / len(scored_vals), 4) if scored_vals else None,
        "total_refusals": sum(int(r.get("action_error_count", 0) or 0) for r in results),
        "results": results,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[eval] Summary saved to {summary_path}")

    if summary["ok_runs"] < summary["total_runs"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
