"""Thin Kaggle submission notebook entrypoint.

Keep Kaggle notebooks thin:
1. Optionally boot vLLM / SGLang on http://127.0.0.1:8000/v1 (within the 15-min startup limit).
2. Stage the built standalone `agent.py` at `/kaggle/working/agent.py`.
3. Launch `GGAInferenceServer()`.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

WORKING_DIR = Path("/kaggle/working")
AGENT_DEST = WORKING_DIR / "agent.py"

# Point this at your uploaded Kaggle dataset containing dist/agent.py
AGENT_SOURCE = Path(os.environ.get("GGA_AGENT_SOURCE", "/kaggle/input/gga-agent-submission/agent.py"))

# Optional local VLM server settings (set GGA_START_VLLM=1 in notebook env to enable)
START_VLLM = os.environ.get("GGA_START_VLLM", "0") == "1"
VLLM_MODEL_PATH = os.environ.get("GGA_VLLM_MODEL", "/kaggle/input/qwen2-5-vl-7b/transformers/default/1")
VLLM_PORT = int(os.environ.get("GGA_VLLM_PORT", "8000"))
SERVER_STARTUP_TIMEOUT_S = 600.0


def wait_for_server(base_url: str, timeout_s: float = SERVER_STARTUP_TIMEOUT_S) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"{base_url.rstrip('/')}/models"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if 200 <= resp.status < 300:
                    print(f"[kaggle] Local model server ready at {base_url}", flush=True)
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Local model server at {base_url} did not become ready within {timeout_s}s")


def maybe_start_vllm() -> subprocess.Popen | None:
    if not START_VLLM:
        return None
    cmd = [
        "python",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        "127.0.0.1",
        "--port",
        str(VLLM_PORT),
        "--model",
        VLLM_MODEL_PATH,
        "--served-model-name",
        "default",
        "--dtype",
        "half",
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.88",
    ]
    log_path = WORKING_DIR / "vllm_server.log"
    print(f"[kaggle] Starting vLLM: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=log_path.open("w"), stderr=subprocess.STDOUT)
    wait_for_server(f"http://127.0.0.1:{VLLM_PORT}/v1")
    return proc


def stage_agent() -> None:
    WORKING_DIR.mkdir(parents=True, exist_ok=True)
    if AGENT_SOURCE.is_file() and AGENT_SOURCE.resolve() != AGENT_DEST.resolve():
        shutil.copy2(AGENT_SOURCE, AGENT_DEST)
    if not AGENT_DEST.is_file():
        raise FileNotFoundError(
            f"Expected bundled agent at {AGENT_DEST} (or {AGENT_SOURCE}). "
            "Build it with `python scripts/build_submission.py`."
        )


def main() -> None:
    server_proc = maybe_start_vllm()
    try:
        stage_agent()
        from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer

        inference_server = GGAInferenceServer()
        if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
            inference_server.serve()
        else:
            inference_server.run_local_gateway()
    finally:
        if server_proc is not None and server_proc.poll() is None:
            server_proc.terminate()


if __name__ == "__main__":
    main()
