# GGA Eval, experiment 1 (turns). Paste over the whole last cell of the evaluation notebook.
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(Path('/kaggle/input').glob('**/gga_eval/runner.py')).parents[1]))
from gga_eval import runner
from patches import turns


def load_model(slow_min=25, judge_after_s=240, limit_min=40):
    """Wait for the model, but stop within minutes if Kaggle's disk is too slow, to save GPU quota."""
    began, said = None, 0.0
    while not MANAGER.wait_until(time.time() - NOTEBOOK_START_TIME + 10):
        now = time.time()
        text = Path(LOG).read_text(errors='replace') if Path(LOG).is_file() else ''
        parts = [(int(k), int(n)) for k, n in re.findall(r'\| (\d+)/(\d+) \[', text) if int(n) > 10]   # not the drafter
        if parts:
            began = began or now
            (done, total), spent = parts[-1], now - began
            expected = spent / max(done, 1) * total / 60
            if now - said >= 60:
                said = now
                print(f'model: {done}/{total} parts after {spent / 60:.1f} min', flush=True)
            if done < total and spent >= judge_after_s and expected > slow_min:
                raise RuntimeError(f'SLOW DISK: {done}/{total} parts in {spent / 60:.1f} min, about {expected:.0f} min '
                                   'in all. Stopped to save GPU time: run the notebook again.')
        if now - NOTEBOOK_START_TIME > limit_min * 60:
            show_log_tail()
            raise RuntimeError(f'the model is not ready: {MANAGER.state}')


def notes(agent):
    model_agent = agent.fallback.gemma
    return {'command': agent.fallback.last_action, 'coach': model_agent.notes,
            'controller': model_agent.ctl_events[-1:], 'turns': model_agent.turn_hold}


assert not RERUN, 'This is the evaluation notebook: do not submit it.'
turns.edit_prompt(SYSTEM_PLAN)     # fails now, not after the first runs, if the patch does not fit this notebook
if chromium.wait():
    print('warning: Chromium install returned an error')
load_model()
Path('/kaggle/working/agent.py').write_text('from __main__ import Agent\n')

both = dict(minutes=5, repeats=2, clients=(MANAGER, BACKGROUND_COACH.client), probe=notes)
runner.run(games=['elematter', 'orbitswarm', 'bounce_back', 'wulfstein'], label='baseline4', **both)
turns.apply(globals())
runner.run(games='dev', label='turns', **both)
