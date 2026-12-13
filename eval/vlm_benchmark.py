"""Local OpenAI-compatible mock VLM server & end-to-end Actor/Coach latency benchmark."""
from __future__ import annotations

import argparse
import io
import json
import statistics
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "kaggle_data", REPO_ROOT / "src"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from gga.protocol import Observation, tools as gga_tools, validate as gga_validate
from gga_team.agent import Agent


class MockVLMServer:
    """In-process OpenAI-compatible HTTP server simulating vLLM / SGLang latencies."""

    def __init__(
        self,
        *,
        actor_latency_ms: float = 25.0,
        coach_latency_ms: float = 40.0,
        emit_controller: bool = True,
    ) -> None:
        self.actor_latency_s = max(0.0, actor_latency_ms / 1000.0)
        self.coach_latency_s = max(0.0, coach_latency_ms / 1000.0)
        self.emit_controller = emit_controller
        self.actor_calls = 0
        self.coach_calls = 0
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str = ""

    def __enter__(self) -> "MockVLMServer":
        owner = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if self.path.rstrip("/").endswith("/models"):
                    self._send_json(200, {"data": [{"id": "default"}]})
                    return
                self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                messages = req.get("messages") or []
                sys_prompt = str((messages[0] or {}).get("content", "")) if messages else ""
                is_coach = "Coach" in sys_prompt

                if is_coach:
                    time.sleep(owner.coach_latency_s)
                    with owner._lock:
                        owner.coach_calls += 1
                    ctrl = (
                        "def decide(state):\n"
                        "    c = state.get('motion_centroid')\n"
                        "    w = state.get('width', 640)\n"
                        "    key = 'ArrowLeft' if (c and c[0] > w // 2) else 'ArrowRight'\n"
                        "    return {'tool': 'sequence', 'params': {'steps': ["
                        "{'keys': [key], 'duration_ms': 400}, {'keys': [], 'duration_ms': 0}]}}\n"
                    ) if owner.emit_controller else None
                    content = json.dumps(
                        {
                            "phase": "playing",
                            "strategy": "Keep player centered on the track using motion centroid.",
                            "menu_click": None,
                            "restart_key": "Space",
                            "controller_code": ctrl,
                        }
                    )
                else:
                    time.sleep(owner.actor_latency_s)
                    with owner._lock:
                        owner.actor_calls += 1
                    content = json.dumps(
                        {
                            "tool": "sequence",
                            "params": {
                                "steps": [
                                    {"keys": ["ArrowRight"], "duration_ms": 400},
                                    {"keys": [], "duration_ms": 0},
                                ]
                            },
                        }
                    )

                self._send_json(
                    200,
                    {
                        "id": "mock-chatcmpl",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
                    },
                )

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, name="mock-vlm-server", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


def _synthetic_frame(step: int, w: int = 640, h: int = 360) -> bytes:
    img = Image.new("RGB", (w, h), (18, 22, 32))
    draw = ImageDraw.Draw(img)
    cx = 120 + (step * 25) % (w - 240)
    cy = h // 2
    draw.rectangle([(cx - 16, cy - 16), (cx + 16, cy + 16)], fill=(40, 210, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def run_benchmark(
    *,
    steps: int = 24,
    actor_latency_ms: float = 25.0,
    coach_latency_ms: float = 40.0,
    emit_controller: bool = True,
) -> dict[str, Any]:
    """Run an end-to-end Agent benchmark against the mock local OpenAI-compatible VLM server."""
    w, h = 640, 360
    specs = gga_tools(w, h)

    with MockVLMServer(
        actor_latency_ms=actor_latency_ms,
        coach_latency_ms=coach_latency_ms,
        emit_controller=emit_controller,
    ) as server:
        agent = Agent(
            config={
                "server": {
                    "enabled": True,
                    "base_url": server.base_url,
                    "model": "default",
                },
                "coach": {
                    "enabled": True,
                    "plan_interval_steps": 4,
                },
            }
        )
        assert agent.client.health_check() is True

        latencies_ms: list[float] = []
        fast_skip_latencies_ms: list[float] = []
        controller_steps = 0
        llm_steps = 0
        refusals = 0
        program_left = 0.0
        last_action: dict[str, Any] = {}

        for i in range(steps):
            elapsed_s = round(0.2 * (i + 1), 2)
            frame = _synthetic_frame(i, w, h)
            obs = Observation(
                image=frame,
                elapsed_s=elapsed_s,
                info={
                    "description": "Stay centered and dodge obstacles.",
                    "controls": "Press Space to start; use arrow keys to steer.",
                    "width": w,
                    "height": h,
                    "remaining_s": max(0.0, 60.0 - elapsed_s),
                },
                frames=[(elapsed_s, frame)],
                held={"keys": [], "buttons": [], "pointer": None},
                program_left_s=program_left,
                last_action=last_action,
                frame=4 * (i + 1),
            )
            t0 = time.perf_counter()
            act = agent.step(obs, specs)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)

            try:
                gga_validate(act.tool, act.params, w, h)
                last_action = {"tool": act.tool, "ok": True, "error": None}
            except Exception as exc:  # noqa: BLE001
                refusals += 1
                last_action = {"tool": act.tool, "ok": False, "error": str(exc)}

            if act.meta.get("fast_skip"):
                fast_skip_latencies_ms.append(dt_ms)
            if act.meta.get("source") == "coach_controller":
                controller_steps += 1
            if act.meta.get("source") == "llm":
                llm_steps += 1

            # Simulate 200ms grid progression for sequence duration
            if act.tool == "sequence":
                dur_ms = sum(int(s.get("duration_ms", 0)) for s in act.params.get("steps", []))
                program_left = max(0.0, dur_ms / 1000.0 - 0.2)
            else:
                program_left = max(0.0, program_left - 0.2)

        sorted_lat = sorted(latencies_ms)
        p95_idx = min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1))))
        result = {
            "steps": steps,
            "refusals": refusals,
            "actor_http_calls": server.actor_calls,
            "coach_http_calls": server.coach_calls,
            "llm_steps": llm_steps,
            "controller_steps": controller_steps,
            "controller_installed": agent.coach.active_controller is not None,
            "fast_skip_count": len(fast_skip_latencies_ms),
            "fast_skip_max_ms": round(max(fast_skip_latencies_ms), 3) if fast_skip_latencies_ms else None,
            "latency_p50_ms": round(statistics.median(sorted_lat), 2),
            "latency_p95_ms": round(sorted_lat[p95_idx], 2),
            "latency_max_ms": round(max(sorted_lat), 2),
        }
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Agent latency against a mock local VLM server.")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--actor-ms", type=float, default=25.0)
    parser.add_argument("--coach-ms", type=float, default=40.0)
    parser.add_argument("--no-controller", action="store_true")
    args = parser.parse_args()

    res = run_benchmark(
        steps=args.steps,
        actor_latency_ms=args.actor_ms,
        coach_latency_ms=args.coach_ms,
        emit_controller=not args.no_controller,
    )
    print(json.dumps(res, indent=2))
    if res["refusals"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
