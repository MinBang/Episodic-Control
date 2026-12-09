"""Per-run output folder: config.json, episodes.csv, results.csv, test_results.csv."""
import csv
import json
import math
import os
import time
from pathlib import Path


# the repository folder (next to install.sh / run.sh); runs/ is created there
PROJECT_DIR = Path(__file__).resolve().parents[2]


def resolve_output_dir(output_dir):
    """Relative output folders are relative to the project folder (next to
    install.sh), or to $EPISODIC_RUNS_ROOT, which the tests use so that they
    never touch real runs."""
    base = Path(output_dir)
    if not base.is_absolute():
        root = os.environ.get('EPISODIC_RUNS_ROOT')
        base = (Path(root) if root else PROJECT_DIR) / base
    return base


def make_run_dir(output_dir, game_id, algorithm):
    base = resolve_output_dir(output_dir)
    name = '%s_%s_%s' % (game_id, algorithm, time.strftime('%Y%m%d-%H%M%S'))
    run_dir = base / name
    n = 1
    while run_dir.exists():
        n += 1
        run_dir = base / ('%s_%d' % (name, n))
    run_dir.mkdir(parents=True)
    return run_dir


def _fmt(value):
    if isinstance(value, float):
        return '' if math.isnan(value) else '%.6g' % value
    return value


class RunLogger(object):
    EPISODE_FIELDS = ['phase', 'epoch', 'episode', 'steps', 'reward', 'game_over', 'game_score',
                      'total_steps', 'duration', 'epsilon', 'memory', 'new_states', 'repeated_states',
                      'replaced_states']
    EPOCH_FIELDS = ['epoch', 'episodes', 'total_reward', 'avg_reward', 'games', 'avg_game_score',
                    'steps', 'total_steps', 'duration']

    def __init__(self, run_dir, config=None):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if config is not None:
            with open(self.run_dir / 'config.json', 'w') as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
        self._files = {}

    def _writer(self, name, fields):
        if name not in self._files:
            path = self.run_dir / name
            new = not path.exists()
            f = open(path, 'a', newline='', buffering=1)  # line buffered: readable while running
            w = csv.writer(f)
            if new:
                w.writerow(fields)
            self._files[name] = (f, w)
        return self._files[name][1]

    def log_episode(self, r):
        s = r.agent_stats or {}
        self._writer('episodes.csv', self.EPISODE_FIELDS).writerow([_fmt(v) for v in [
            r.phase, r.epoch, r.episode, r.steps, float(r.reward), int(r.game_over),
            float(r.game_score), r.total_steps, r.duration, s.get('epsilon', ''), s.get('memory', ''),
            *([s.get('last_added', ''), s.get('last_repeats', ''), s.get('last_replaced', '')]
              if r.phase == 'train' else ['', '', ''])]])

    def log_epoch(self, r):
        name = 'results.csv' if r.phase == 'train' else 'test_results.csv'
        self._writer(name, self.EPOCH_FIELDS).writerow([_fmt(v) for v in [
            r.epoch, r.episodes, float(r.total_reward), r.avg_reward, r.games, r.avg_game_score,
            r.steps, r.total_steps, r.duration]])

    def write_summary(self, summary):
        """summary.json: what the run list in the GUI shows (status, epochs, best scores)."""
        tmp = self.run_dir / 'summary.json.tmp'
        with open(tmp, 'w') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        tmp.replace(self.run_dir / 'summary.json')

    def close(self):
        for f, _ in self._files.values():
            f.close()
        self._files = {}
