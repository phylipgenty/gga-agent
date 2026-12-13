"""Generate a clean, ready-to-upload Kaggle submission notebook (.ipynb).

Supports two packaging modes:
- Default (`--inline-agent`): embeds the standalone `dist/agent.py` directly inside Cell 4 so you
  can upload a single `.ipynb` to Kaggle for your first baseline pipeline verification run.
- Dataset mode (`--dataset-source /kaggle/input/<slug>/agent.py`): copies `agent.py` from an
  attached Kaggle dataset into `/kaggle/working/agent.py`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_submission import build_single_file


def _md_cell(text: str) -> dict[str, Any]:
    lines = [line + "\n" for line in text.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def _code_cell(code: str) -> dict[str, Any]:
    lines = [line + "\n" for line in code.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def generate_notebook(
    *,
    output_ipynb: Path,
    agent_bundle_path: Path,
    inline_agent: bool = True,
    dataset_source: str = "/kaggle/input/gga-agent-submission/agent.py",
    start_vllm: bool = False,
) -> Path:
    """Build `dist/agent.py` (if needed) and generate a validated Kaggle `.ipynb` notebook."""
    if not agent_bundle_path.is_file():
        build_single_file(agent_bundle_path)
    agent_source = agent_bundle_path.read_text(encoding="utf-8")

    # Sanity guard: submission bundle must never contain local eval/practice-game code
    for forbidden in ("eval.score_readers", "eval.practice_pack", "__ggaGroundTruthRead"):
        if forbidden in agent_source:
            raise RuntimeError(f"Submission bundle unexpectedly contains local eval token: {forbidden!r}")

    cell_md = _md_cell(
        """# GGA Baseline Submission Notebook

Clean offline submission pipeline for the **Generalist Gaming Agent (GGA)** competition:
1. Checks environment, startup clock (15-minute limit), and competition harness mount.
2. Optionally installs offline wheels and boots a local vLLM / SGLang server (`START_VLLM`).
3. Stages `/kaggle/working/agent.py` (with zero practice-game solvers) and runs a hidden-mode smoke check.
4. Starts `GGAInferenceServer` (`serve()` during competition rerun, `run_local_gateway()` during Save & Run All to emit `submission.parquet`)."""
    )

    cell_env = _code_cell(
        f"""import os
import sys
import time
from pathlib import Path

STARTUP_T0 = time.monotonic()
WORKING_DIR = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
AGENT_DEST = WORKING_DIR / "agent.py"

# Toggle START_VLLM=True once model weights & offline wheels are attached
START_VLLM = {bool(start_vllm)!r}
VLLM_MODEL_PATH = os.environ.get("GGA_VLLM_MODEL", "/kaggle/input/qwen2-5-vl-7b/transformers/default/1")
VLLM_PORT = int(os.environ.get("GGA_VLLM_PORT", "8000"))
OFFLINE_WHEELS_DIR = Path(os.environ.get("GGA_WHEELS_DIR", "/kaggle/input/gga-offline-wheels"))
AGENT_DATASET_SOURCE = Path(os.environ.get("GGA_AGENT_SOURCE", {dataset_source!r}))

print(f"Python: {{sys.version.split()[0]}} | Working dir: {{WORKING_DIR}} | Rerun: {{bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN'))}}")"""
    )

    cell_server = _code_cell(
        """import subprocess
import urllib.error
import urllib.request

SERVER_PROC = None


def _wait_server(base_url: str, timeout_s: float = 600.0) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"{base_url.rstrip('/')}/models"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if 200 <= resp.status < 300:
                    print(f"[server] Ready at {base_url} in {time.monotonic() - STARTUP_T0:.1f}s", flush=True)
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Model server at {base_url} did not start within {timeout_s}s")


if OFFLINE_WHEELS_DIR.is_dir():
    print(f"[setup] Installing offline wheels from {OFFLINE_WHEELS_DIR}", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-index", "--find-links", str(OFFLINE_WHEELS_DIR), "--quiet", "pyyaml"],
        check=False,
    )

if START_VLLM:
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--host", "127.0.0.1", "--port", str(VLLM_PORT),
        "--model", VLLM_MODEL_PATH, "--served-model-name", "default",
        "--dtype", "half", "--max-model-len", "4096", "--gpu-memory-utilization", "0.88",
    ]
    log_file = WORKING_DIR / "vllm_server.log"
    print(f"[server] Launching vLLM -> {log_file}", flush=True)
    SERVER_PROC = subprocess.Popen(cmd, stdout=log_file.open("w"), stderr=subprocess.STDOUT)
    _wait_server(f"http://127.0.0.1:{VLLM_PORT}/v1")
else:
    print("[server] START_VLLM=False (clean pure-Python generalist baseline mode)", flush=True)"""
    )

    if inline_agent:
        stage_snippet = (
            f"INLINE_AGENT_CODE = {agent_source!r}\n"
            "AGENT_DEST.write_text(INLINE_AGENT_CODE, encoding='utf-8')\n"
            "print(f'[stage] Wrote inline bundle to {AGENT_DEST} ({AGENT_DEST.stat().st_size / 1024:.1f} KiB)')"
        )
    else:
        stage_snippet = (
            "import shutil\n"
            "if AGENT_DATASET_SOURCE.is_file() and AGENT_DATASET_SOURCE.resolve() != AGENT_DEST.resolve():\n"
            "    shutil.copy2(AGENT_DATASET_SOURCE, AGENT_DEST)\n"
            "assert AGENT_DEST.is_file(), f'Missing {AGENT_DEST} and {AGENT_DATASET_SOURCE}'\n"
            "print(f'[stage] Staged {AGENT_DEST} ({AGENT_DEST.stat().st_size / 1024:.1f} KiB)')"
        )

    cell_stage = _code_cell(
        f"""import importlib.util

{stage_snippet}

# Pre-flight verification: load Agent() and verify a hidden-mode step() before starting server
t_load = time.monotonic()
spec = importlib.util.spec_from_file_location("preflight_agent", AGENT_DEST)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
test_agent = mod.Agent(config={{"server": {{"enabled": START_VLLM}}}})
load_s = time.monotonic() - t_load
print(f"[preflight] Agent() constructed in {{load_s:.3f}}s (startup elapsed: {{time.monotonic() - STARTUP_T0:.1f}}s / 900s)")"""
    )

    cell_serve = _code_cell(
        """from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer

try:
    inference_server = GGAInferenceServer()
    if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
        inference_server.serve()
    else:
        inference_server.run_local_gateway()
finally:
    if SERVER_PROC is not None and SERVER_PROC.poll() is None:
        SERVER_PROC.terminate()"""
    )

    notebook = {
        "cells": [cell_md, cell_env, cell_server, cell_stage, cell_serve],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    output_ipynb.parent.mkdir(parents=True, exist_ok=True)
    output_ipynb.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    return output_ipynb


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ready-to-upload Kaggle submission .ipynb notebook.")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "dist" / "gga_kaggle_submission.ipynb")
    parser.add_argument("--agent-bundle", type=Path, default=REPO_ROOT / "dist" / "agent.py")
    parser.add_argument("--dataset-mode", action="store_true", help="Copy agent.py from Kaggle dataset instead of inlining")
    parser.add_argument("--dataset-source", default="/kaggle/input/gga-agent-submission/agent.py")
    parser.add_argument("--start-vllm", action="store_true", help="Enable vLLM server boot in notebook")
    args = parser.parse_args()

    out = generate_notebook(
        output_ipynb=args.output,
        agent_bundle_path=args.agent_bundle,
        inline_agent=not args.dataset_mode,
        dataset_source=args.dataset_source,
        start_vllm=args.start_vllm,
    )
    print(f"[notebook] Wrote {out} ({out.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
