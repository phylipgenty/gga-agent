# GGA Eval, experiment 4 (get unstuck). Paste over the whole last cell of the evaluation notebook.
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(Path('/kaggle/input').glob('**/gga_eval/runner.py')).parents[1]))
from gga_eval import runner
from patches import unstuck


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
            'controller': model_agent.ctl_events[-1:], 'turns': model_agent.turn_hold,
            'inputs': model_agent._log_text(2), 'stuck': dict(model_agent.watch.count)}


assert not RERUN, 'This is the evaluation notebook: do not submit it.'
MOVERS = ['bounce_back', 'canvas_cruiser', 'froggit', 'radius_raid', 'space_huggers', 'wulfstein']


def play(act, label, **what):
    """Play with the reflex acting (act=True) or only counting; prints and returns the time spent stuck."""
    undo = unstuck.apply(globals(), act=act)
    try:
        runner.run(label=label, clients=(MANAGER, BACKGROUND_COACH.client), probe=notes, **what)
    finally:
        undo()
    total = unstuck.report()
    print(f'{label}: all games', total)
    for number, game in enumerate((g for g in unstuck.GAMES if g['seconds'] > 5), 1):      # in the order played
        print(f'{label}: game {number}', {k: round(v, 1) for k, v in game.items()})
    return total


unstuck.apply(globals())()         # on and off again: if the patch does not fit this notebook, fail before the model loads
if chromium.wait():
    print('warning: Chromium install returned an error')
load_model()
Path('/kaggle/working/agent.py').write_text('from __main__ import Agent\n')

before = play(False, 'check-off', games=MOVERS, minutes=2)
after = play(True, 'check-on', games=MOVERS, minutes=2)
print('CHECK: seconds stuck per game-minute:', before['stuck_s_per_min'], 'without the reflex,', after['stuck_s_per_min'], 'with it')
if not before['stuck'] or after['stuck_s_per_min'] > 0.5 * before['stuck_s_per_min']:
    print('STOPPED: the reflex did not halve the time spent stuck, so the full run would waste GPU time. Send this log.')
else:
    play(True, 'unstuck', games='dev', minutes=5, repeats=2)
