# GGA Agent (`gga-agent`)

Shared repository for local development, offline evaluation, and Kaggle submission packaging for the **Generalist Gaming Agent (GGA)** competition.

## Repository Structure

```text
gga-agent/
├── .gitignore                  # Ignores kaggle_data/, data/, assets/, kit/, weights/, dist/, runs/, *.mp4
├── README.md                   # Local setup, Kaggle build command, team conventions
├── pyproject.toml              # Package config & dev dependencies
├── configs/
│   ├── default.yaml            # Decoding params (temp=0.0), timing cadence, safety thresholds
│   └── local_eval.yaml         # Seed list, game list, timeouts
├── src/
│   └── gga_team/
│       ├── __init__.py
│       ├── agent.py            # Main Agent class (__init__ and step(obs, tools) -> Action)
│       ├── router.py           # Episode boundary detection, real-time vs turn-based routing
│       ├── actor.py            # Fast action generator (~200-250ms cadence, sequence + skip)
│       ├── coach.py            # Background async planner, rule discovery, sandboxed Python controller
│       ├── memory.py           # Per-game episodic state, post-death notes, dead-click/key blacklist
│       ├── perception.py       # Frame diffing (obs.frames / obs.history), score/UI detector, cropping
│       ├── safety.py           # Protocol validation, frozen-screen unsticker, timeouts, exception -> skip
│       └── server_client.py    # Localhost vLLM / SGLang / llama.cpp async/sync HTTP client
├── eval/
│   ├── run_local_suite.py      # Runs agent across local test games, logs latency, refusals, & scores
│   ├── score_readers/          # Custom canvas/DOM score extractors for local browser games
│   └── replay_viewer.py        # Inspects step-by-step screenshots, coach notes, and refused actions
├── scripts/
│   ├── build_submission.py     # Bundles src/gga_team into a standalone agent.py & Kaggle zip
│   └── setup_local.sh          # Installs playwright==1.60.0, pillow, chromium, and verifies kaggle_data
└── tests/
    ├── test_protocol.py        # Verifies Action schemas against gga.protocol.NAMED_KEYS & viewport bounds
    ├── test_memory_reset.py    # Ensures episode state wipes cleanly when obs.elapsed_s resets
    └── test_safety.py          # Simulates frozen frames, 90s timeout guards, and refused actions
```

## Local Setup

1. Place the downloaded Kaggle competition bundle (`assets/`, `gga/`, `kaggle_evaluation/`, `kit/`, `games.json`, etc.) inside `./kaggle_data/` (already git-ignored).
2. Install dependencies:

```bash
# Linux / macOS
bash scripts/setup_local.sh

# Windows PowerShell
pip install -e ".[dev]"
pip install playwright==1.60.0 pillow
playwright install chromium
```

3. Run the unit test suite:

```bash
# Linux / macOS
PYTHONPATH=./kaggle_data:./src pytest -v

# Windows PowerShell
$env:PYTHONPATH=".\kaggle_data;.\src"; pytest -v
```

4. Run the official single-game smoke test:

```bash
# Linux / macOS
PYTHONPATH=./kaggle_data GGA_HEADLESS=1 python -m gga.game --game off_line --agent src/gga_team/agent.py --minutes 1

# Windows PowerShell (recommended: includes Windows SIGKILL teardown shim for gga.agent_worker)
.\.venv\Scripts\python.exe eval/run_local_suite.py --games off_line --seeds 42 --minutes 1
```

5. Run the multi-game local evaluation suite:

```bash
PYTHONPATH=./kaggle_data:./src python eval/run_local_suite.py --config configs/local_eval.yaml
```

## Kaggle Submission Build

Bundle `src/gga_team/` into a self-contained single-file `dist/agent.py` (and optional dataset archive `dist/gga_submission.zip`) with automatic smoke verification:

```bash
PYTHONPATH=./kaggle_data:./src python scripts/build_submission.py --output dist/agent.py --zip dist/gga_submission.zip
```

Keep the Kaggle submission notebook thin:
1. Start SGLang / vLLM / llama.cpp on `http://127.0.0.1:8000/v1` (within the 15-minute startup window).
2. Copy the built `agent.py` to `/kaggle/working/agent.py`.
3. Import and run `GGAInferenceServer().run()`.

## Team Conventions

- **Branch protection on `main`**: no direct pushes; open PRs with passing `pytest` checks.
- **Never commit `kaggle_data/`, `assets/`, `kit/`, `weights/`, or `runs/`**.
- **Protocol discipline**: every action passes through `safety.validate_action()` before leaving `Agent.step()`.
- **Non-blocking execution**: while a `sequence` macro is still active, `Agent.step()` immediately returns `Action("skip", {})` in `<5 ms` to avoid cancelling active inputs.
- **Episode hygiene**: any drop in `obs.elapsed_s` (or equal `elapsed_s` with empty `last_action`) immediately resets `Memory`, stops any background `Coach` thread/controller, and logs the episode transition.
