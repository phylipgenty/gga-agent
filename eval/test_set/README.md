# Test set and Kaggle evaluation

20 browser games (14 dev, 6 held-out) with score readers, played by the competition's own gateway
(`kaggle_evaluation/gga_gateway.py`), so timing, transport and scoring match a real submission.
Sources, licences and what testing found: the test-set document in Divin's workspace.

| File | What it is |
| --- | --- |
| `build_pack.py` | Assembles `practice_pack/testset`; `--zip` also writes `practice_pack/gga-testset.zip` for Kaggle |
| `extra_games.json` | Our 7 added games with their readers, and our changes to the GGA Practice Pack |
| `gga_eval/runner.py` | Runs in the notebook: serves the agent, starts the gateway, times the model, writes the report |
| `gga_eval/recorder.py` | Keeps each action, the agent's notes and a screenshot every 10 s, for dev games only |
| `patches/` | Experiments: changes to the baseline agent that can be switched on and off |
| `cells/` | Whole notebook cells to paste, one per experiment (`exp1_turns.py`, `exp2_feedback.py`, `exp3_coach_move.py`, `exp4_stuck.py`). They stop early when the model loads too slowly |
| `gga_eval/play.py` | Runs in its own process: the gateway, pointed at our games |

## On Kaggle

Upload `gga-testset.zip` as a **private** dataset and attach it. Then use one of these as a notebook cell.

**Free check, no GPU:** a new notebook with the accelerator off, internet off, the competition and the dataset attached.

```python
import sys
from pathlib import Path
sys.path.insert(0, str(next(Path('/kaggle/input').glob('**/gga_eval/runner.py')).parents[1]))
from gga_eval import runner

runner.setup_browser(runner.find_harness())
Path('/kaggle/working/agent.py').write_text('from gga_eval.runner import IdleAgent as Agent\n')
runner.run(games='all', minutes=1, label='idle-check')
```

**Score the baseline agent:** in a copy of the baseline notebook, replace the whole last cell (the one that ends in
`GGAInferenceServer().run()`).

```python
import sys
sys.path.insert(0, str(next(Path('/kaggle/input').glob('**/gga_eval/runner.py')).parents[1]))
from gga_eval import runner

assert not RERUN, 'This is the evaluation notebook: do not submit it.'
if chromium.wait():
    print('warning: Chromium install returned an error')
MANAGER.wait_until(40 * 60)      # not SERVE_AT_S: no 15-minute limit applies here, and reading the model can be slow
if MANAGER.state != 'ready':
    show_log_tail()
    raise RuntimeError(f'the model is not ready: {MANAGER.state}')
Path('/kaggle/working/agent.py').write_text('from __main__ import Agent\n')


def notes(agent):      # recorded next to each action
    model_agent = agent.fallback.gemma
    return {'command': agent.fallback.last_action, 'coach': model_agent.notes, 'controller': model_agent.ctl_events[-1:],
            'turns': model_agent.turn_hold}


# the actor calls the model through MANAGER, the background coach through its own client
runner.run(games='smoke', minutes=1, clients=(MANAGER, BACKGROUND_COACH.client), probe=notes)
# then: games='dev', minutes=5, repeats=2
```

**Compare a change:** keep the cell above up to `notes`, then end it like this. Both versions share one model load, and
the same repeat always plays the same seeds. Patches are in `patches/`; each says what it changes.

```python
from patches import turns

both = dict(minutes=5, repeats=2, clients=(MANAGER, BACKGROUND_COACH.client), probe=notes)
runner.run(games='dev', label='baseline', **both)
undo = turns.apply(globals())
runner.run(games='dev', label='turns', **both)
```

`games` is `smoke`, `dev`, `heldout`, `all` or a list of ids. The notebook writes no `submission.parquet`, so it
cannot be submitted by mistake.

## Reading the result

- `summary.json`: the mean score, games that failed (`not_ok`) or rendered slower than real time (`slow`), and the
  model's reply times. A game that never finished counts as 0.
- `cut_short`: games stopped by the time limit before their last minute. Their scores are too low; the runner allows
  for rendering down to a quarter of real time, so this should stay empty.
- Slow rendering does not give the actor more time: the gateway charges each reply as if the game ran at full speed.
  The background coach does gain, since it thinks in real time while the game crawls. Compare versions only between
  runs on the same type of machine.
- `eval-<label>.zip` in the notebook's output holds everything below; `record/` shows what the agent did and saw.
- `results.csv`: a row per game. `model_calls.csv`: a row per model call.
- Held-out games appear only in the mean on screen. Their rows are in `results.csv`: do not read them while developing.
- Compare versions on the same games, minutes and repeats. Repeat `k` always uses the same game seeds.
