"""Finished / stopped runs on disk, for continuing or testing them.

A run folder (``src/runs/<Game>_<algo>_<time>/``) has ``config.json``, the CSV
files, ``checkpoint_latest.pkl`` and ``summary.json``. Older folders without
``summary.json`` are summarised from ``results.csv``.
"""
import csv
import dataclasses
import json
import shutil
import time
from pathlib import Path

from common import params

from .logger import resolve_output_dir
from .trainer import CHECKPOINT_NAME

SRC_DIR = Path(__file__).resolve().parent.parent


@dataclasses.dataclass
class RunInfo:
    path: Path
    config: dict          # config.json (game, algorithm, *_config)
    summary: dict         # summary.json or what results.csv gives

    @property
    def name(self):
        return self.path.name

    @property
    def game(self):
        return self.config.get('game')

    @property
    def algorithm(self):
        return self.config.get('algorithm')

    @property
    def checkpoint(self):
        p = self.path / CHECKPOINT_NAME
        return p if p.exists() else None

    @property
    def checkpoint_size(self):
        p = self.checkpoint
        return p.stat().st_size if p else 0

    @property
    def epochs_done(self):
        return self.summary.get('epochs_done') or 0

    def config_of(self, config_cls, key):
        """``config_cls`` from config.json[key]; fields this version does not know
        (or invalid values) are left at their defaults."""
        saved = legacy_filled(config_cls, self.config.get(key))
        values = {}
        for f in params.fields_of(config_cls):
            if f.name in saved:
                try:
                    values[f.name] = params.parse_value(f, saved[f.name])
                except ValueError:
                    pass
        return config_cls(**values)

    def experiment(self):
        """Experiment that continues this run from its checkpoint (same settings)."""
        from envs import AtariConfig, RewardConfig
        from rl import get_algorithm
        from .config import TrainerConfig
        from .session import Experiment
        tc = self.config_of(TrainerConfig, 'trainer_config')
        tc.resume = str(self.checkpoint) if self.checkpoint else ''
        return Experiment(self.game, self.algorithm,
                          self.config_of(get_algorithm(self.algorithm).config_cls, 'algo_config'),
                          self.config_of(AtariConfig, 'env_config'), tc,
                          self.config_of(RewardConfig, 'reward_config'))

    @property
    def size(self):
        return sum(f.stat().st_size for f in self.path.iterdir() if f.is_file())

    def is_active(self, seconds=120):
        """True if a training may still be writing here (files changed in the last
        ``seconds`` and not marked finished / stopped)."""
        if self.summary.get('status') in ('finished', 'stopped'):
            newest = 0.0
        else:
            newest = max((f.stat().st_mtime for f in self.path.iterdir() if f.is_file()), default=0.0)
        return time.time() - newest < seconds

    @property
    def finished(self):
        epochs = (self.config.get('trainer_config') or {}).get('epochs') or 0
        return self.summary.get('status') == 'finished' or (epochs and self.epochs_done >= epochs)


# values that config.json files written before a field existed implicitly used
LEGACY_VALUES = {'AtariConfig': {'crop_top': 0, 'crop_bottom': 0}}


def legacy_filled(config_cls, saved):
    """``saved`` plus the old behaviour for fields it does not have yet (so a run
    is continued exactly as it was trained, e.g. without cropping)."""
    out = dict(LEGACY_VALUES.get(config_cls.__name__, {}))
    out.update(saved or {})
    return out


def _read_json(path):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _summary_from_csv(run_dir):
    out = {'status': 'unknown', 'epochs_done': 0}
    try:
        with open(run_dir / 'results.csv', newline='') as f:
            rows = list(csv.DictReader(f))
    except OSError:
        return out
    # best game score and episode count from episodes.csv (finished training games)
    try:
        with open(run_dir / 'episodes.csv', newline='') as f:
            best, episodes = None, 0
            for row in csv.DictReader(f):
                if row.get('phase') != 'train':
                    continue
                episodes += 1
                if row.get('game_over') == '1' and row.get('game_score') not in (None, ''):
                    score = float(row['game_score'])
                    best = score if best is None or score > best else best
            out['best_game_score'], out['train_episodes'] = best, episodes
    except (OSError, ValueError):
        pass
    if rows:
        last = rows[-1]
        out['epochs_done'] = int(float(last.get('epoch') or 0))
        out['total_steps'] = int(float(last.get('total_steps') or 0))
        for key, col in (('last_epoch_avg_reward', 'avg_reward'), ('last_epoch_avg_score', 'avg_game_score')):
            try:
                out[key] = float(last.get(col)) if last.get(col) not in (None, '') else None
            except ValueError:
                out[key] = None
    return out


def read_run(run_dir):
    run_dir = Path(run_dir)
    config = _read_json(run_dir / 'config.json')
    if not isinstance(config, dict):
        return None
    summary = _read_json(run_dir / 'summary.json')
    if not isinstance(summary, dict):
        summary = _summary_from_csv(run_dir)
    return RunInfo(run_dir, config, summary)


def run_base_dir(output_dir='runs'):
    return resolve_output_dir(output_dir)


def list_runs(game_id=None, output_dirs=('runs',)):
    """Runs (newest first), optionally only those of ``game_id``."""
    seen, runs = set(), []
    for out in output_dirs:
        base = run_base_dir(out)
        if not base.is_dir():
            continue
        for d in base.iterdir():
            key = d.resolve()
            if not d.is_dir() or key in seen:
                continue
            seen.add(key)
            info = read_run(d)
            if info is not None and (game_id is None or info.game == game_id):
                runs.append(info)
    runs.sort(key=lambda r: r.path.stat().st_mtime, reverse=True)
    return runs


def delete_run(run):
    """Delete a run folder. Refuses folders that are not run folders or that a
    training may still be writing to. Returns the freed bytes."""
    path = Path(run.path)
    if not (path / 'config.json').exists():
        raise ValueError('%s is not a run folder' % path)
    if run.is_active():
        raise RuntimeError('%s is still being written to (a training is running?)' % path.name)
    size = run.size
    shutil.rmtree(path)
    return size
