"""Main GGA Agent entrypoint implementing __init__ and step(obs, tools) -> Action."""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any

# Support both package import (`from gga_team.agent import Agent`) and direct file
# loading by `gga.agent_worker.load_agent("src/gga_team/agent.py")` or Kaggle.
if not __package__:
    _src_root = str(Path(__file__).resolve().parent.parent)
    if _src_root not in sys.path:
        sys.path.insert(0, _src_root)

from gga.protocol import Action, Observation, ToolSpec

from gga_team.actor import Actor, ActorConfig
from gga_team.coach import Coach, CoachConfig
from gga_team.memory import EpisodeMemory
from gga_team.perception import Perception
from gga_team.router import Router, TransitionKind
from gga_team.safety import (
    FrozenScreenUnsticker,
    SafetyConfig,
    run_with_timeout,
    safe_action,
    viewport_from_obs_or_tools,
)
from gga_team.server_client import LocalLLMClient, ServerConfig

logger = logging.getLogger("gga_team.agent")

DEFAULT_CONFIG: dict[str, Any] = {
    "decoding": {"temperature": 0.0, "top_p": 1.0, "max_tokens": 256, "seed": 42},
    "server": {
        "enabled": False,
        "base_url": "http://127.0.0.1:8000/v1",
        "model": "default",
        "api_key": "EMPTY",
        "connect_timeout_s": 1.5,
        "request_timeout_s": 4.0,
    },
    "cadence": {
        "target_step_ms": 200.0,
        "active_program_skip_threshold_s": 0.15,
        "default_sequence_duration_ms": 400,
        "turn_based_tap_hold_ms": 100,
    },
    "perception": {
        "downsample_width": 160,
        "downsample_height": 90,
        "frame_diff_threshold": 1.5,
        "ui_region_top_ratio": 0.15,
        "ui_change_threshold": 2.0,
    },
    "coach": {
        "enabled": True,
        "plan_interval_steps": 20,
        "controller_timeout_ms": 25.0,
        "max_controller_errors": 3,
    },
    "safety": {
        "decision_timeout_s": 80.0,
        "frozen_frame_limit": 12,
        "max_consecutive_refusals": 3,
        "max_restart_reopen_attempts": 2,
        "unsticker_keys": ["Space", "Enter", "r", "Escape"],
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _load_yaml_config(config_path: str | Path | None = None) -> dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    candidate = Path(config_path) if config_path is not None else (
        Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
    )
    if not candidate.is_file():
        return cfg
    try:
        import yaml  # type: ignore[import-untyped]

        loaded = yaml.safe_load(candidate.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            return _deep_merge(cfg, loaded)
    except Exception:  # noqa: BLE001 - fall back to embedded defaults offline
        pass
    return cfg


class Agent:
    """Generalist Gaming Agent implementing the competition Observation -> Action contract."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        merged = _load_yaml_config(config_path)
        if config:
            merged = _deep_merge(merged, config)
        self.config = merged

        dec_cfg = merged["decoding"]
        srv_cfg = merged["server"]
        cad_cfg = merged["cadence"]
        per_cfg = merged["perception"]
        coach_cfg = merged["coach"]
        saf_cfg = merged["safety"]

        self.client = LocalLLMClient(
            ServerConfig(
                enabled=bool(srv_cfg.get("enabled", False)),
                base_url=str(srv_cfg.get("base_url", "http://127.0.0.1:8000/v1")),
                model=str(srv_cfg.get("model", "default")),
                api_key=str(srv_cfg.get("api_key", "EMPTY")),
                temperature=float(dec_cfg.get("temperature", 0.0)),
                top_p=float(dec_cfg.get("top_p", 1.0)),
                max_tokens=int(dec_cfg.get("max_tokens", 256)),
                connect_timeout_s=float(srv_cfg.get("connect_timeout_s", 1.5)),
                request_timeout_s=float(srv_cfg.get("request_timeout_s", 4.0)),
            )
        )
        self.router = Router()
        self.memory = EpisodeMemory()
        self.perception = Perception(
            downsample_width=int(per_cfg.get("downsample_width", 160)),
            downsample_height=int(per_cfg.get("downsample_height", 90)),
            frame_diff_threshold=float(per_cfg.get("frame_diff_threshold", 1.5)),
            ui_region_top_ratio=float(per_cfg.get("ui_region_top_ratio", 0.15)),
            ui_change_threshold=float(per_cfg.get("ui_change_threshold", 2.0)),
        )
        self.safety_config = SafetyConfig(
            decision_timeout_s=float(saf_cfg.get("decision_timeout_s", 80.0)),
            frozen_frame_limit=int(saf_cfg.get("frozen_frame_limit", 12)),
            max_consecutive_refusals=int(saf_cfg.get("max_consecutive_refusals", 3)),
            max_restart_reopen_attempts=int(saf_cfg.get("max_restart_reopen_attempts", 2)),
            unsticker_keys=tuple(saf_cfg.get("unsticker_keys", ("Space", "Enter", "r", "Escape"))),
        )
        self.unsticker = FrozenScreenUnsticker(self.safety_config)
        self.coach = Coach(
            config=CoachConfig(
                enabled=bool(coach_cfg.get("enabled", True)),
                plan_interval_steps=int(coach_cfg.get("plan_interval_steps", 20)),
                controller_timeout_ms=float(coach_cfg.get("controller_timeout_ms", 25.0)),
                max_controller_errors=int(coach_cfg.get("max_controller_errors", 3)),
            ),
            client=self.client,
        )
        self.actor = Actor(
            config=ActorConfig(
                target_step_ms=float(cad_cfg.get("target_step_ms", 200.0)),
                active_program_skip_threshold_s=float(cad_cfg.get("active_program_skip_threshold_s", 0.15)),
                default_sequence_duration_ms=int(cad_cfg.get("default_sequence_duration_ms", 400)),
                turn_based_tap_hold_ms=int(cad_cfg.get("turn_based_tap_hold_ms", 100)),
            ),
            client=self.client,
        )

    @property
    def last_elapsed_s(self) -> float | None:
        return self.router.last_elapsed_s

    def _handle_episode_reset(self, reason: str | None) -> None:
        prev_episode = self.memory.episode_id
        self.coach.reset()
        self.perception.reset()
        self.memory.reset(new_episode_id=prev_episode + 1)
        logger.info("Episode transition -> episode=%d reason=%s", self.memory.episode_id, reason)

    def _decide(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        t0 = time.perf_counter()

        # 1. Detect episode boundary or in-episode reload/relaunch
        route = self.router.route(obs)
        if route.transition == TransitionKind.NEW_GAME:
            self._handle_episode_reset(route.restart_reason)
        elif route.transition == TransitionKind.GAME_RESTART:
            self.memory.soft_restart(
                reason=route.restart_reason or "restart",
                max_restarts=self.safety_config.max_restart_reopen_attempts,
            )

        self.memory.last_elapsed_s = float(obs.elapsed_s)
        self.memory.step_count += 1
        self.memory.game_mode = route.mode.value

        # 2. Non-blocking fast-skip (<5 ms) when an active sequence macro is still executing
        if route.transition == TransitionKind.NONE and self.actor.should_fast_skip(obs, self.memory):
            action = Action(
                tool="skip",
                params={},
                meta={
                    "episode": self.memory.episode_id,
                    "fast_skip": True,
                    "program_left_s": round(float(obs.program_left_s), 3),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                },
            )
            self.memory.record_sent(obs.elapsed_s, action.tool, action.params)
            return action

        # 3. Frame diffing, motion/entity tracking, HUD change & button candidate detection
        perc = self.perception.analyze(obs, detect_buttons=not self.memory.opened)
        if perc.is_frozen:
            self.memory.frozen_streak += 1
        else:
            self.memory.frozen_streak = 0

        # 4. Ingest feedback from obs.last_action (refusals, drops, empirical action effects)
        self.memory.record_outcome(
            obs.last_action,
            frame_diff=perc.frame_diff,
            diff_threshold=self.perception.frame_diff_threshold,
            motion_vector=perc.motion_vector,
            ui_changed=perc.ui_changed,
            scene_changed=perc.scene_changed,
        )

        # Refine mode using observed intra-step dynamics
        mode = self.router.classify_mode(obs, intra_step_diff=perc.intra_step_diff)
        self.memory.game_mode = mode.value

        # 5. Sync and schedule background Coach (replan immediately on major scene transitions)
        self.coach.sync_to_memory(self.memory)
        self.coach.maybe_schedule(obs, self.memory, force=perc.scene_changed)

        width, height = viewport_from_obs_or_tools(obs, tools)

        # 6. Frozen-screen unsticker override
        if self.unsticker.should_trigger(self.memory):
            action = self.unsticker.next_action(
                self.memory,
                width,
                height,
                button_candidates=perc.button_candidates,
            )
        else:
            action = self.actor.act(
                obs=obs,
                tools=tools,
                memory=self.memory,
                perception=perc,
                mode=mode,
                coach=self.coach,
                width=width,
                height=height,
            )

        action.meta.setdefault("episode", self.memory.episode_id)
        action.meta["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

        # 7. Strict pre-flight validation against gga.protocol, NAMED_KEYS, and viewport bounds
        validated = safe_action(
            action,
            width=width,
            height=height,
            held=obs.held,
            tools=tools,
        )
        self.memory.record_sent(obs.elapsed_s, validated.tool, validated.params)
        return validated

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        """One decision turn with hard timeout protection and exception -> skip wrapper."""
        return run_with_timeout(
            lambda: self._decide(obs, tools),
            timeout_s=self.safety_config.decision_timeout_s,
            meta_tag=f"ep{self.memory.episode_id}_s{self.memory.step_count + 1}",
        )
