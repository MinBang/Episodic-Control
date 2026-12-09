"""Saved settings per game.

``src/.settings/games/<GameId>.json`` (or ``$EPISODIC_SETTINGS_DIR/games``)
holds the values a person saved for one game. Only values that differ from
the defaults are stored, so a field nobody changed keeps following the
defaults. The GUI opens a game with its saved values; the CLI uses them with
``--use-saved``.

    {"game": "MsPacman", "algorithm": "mfec", "saved_at": "2026-12-09T03:55:00",
     "values": {"MFECConfig": {"epsilon_start": 1.0}, "RewardConfig": {...}}}
"""
import json
import os
import shutil
import time
from pathlib import Path

from common import params

SRC_DIR = Path(__file__).resolve().parent.parent


def settings_dir():
    base = os.environ.get('EPISODIC_SETTINGS_DIR')
    return (Path(base) if base else SRC_DIR / '.settings') / 'games'


def path_for(game_id):
    return settings_dir() / ('%s.json' % game_id)


def exists(game_id):
    return path_for(game_id).exists()


def load(game_id):
    """The saved preset of ``game_id`` or None. Unreadable files count as missing."""
    path = path_for(game_id)
    if not path.exists():
        return None
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get('values'), dict):
        return None
    _drop_per_run(data['values'])
    return data


def _drop_per_run(values):
    """Remove what is not a setting (older versions saved the checkpoint to
    continue, ``resume``, with the settings: the game then always continued it)."""
    from envs import AtariConfig, RewardConfig
    from rl import list_algorithms
    from .config import TrainerConfig
    classes = [AtariConfig, RewardConfig, TrainerConfig] + [a.config_cls for a in list_algorithms()]
    for cls in classes:
        saved = values.get(cls.__name__)
        if isinstance(saved, dict):
            for f in params.fields_of(cls):
                if f.metadata.get('per_run'):
                    saved.pop(f.name, None)


def changed_values(config):
    """{field: value} of ``config`` settings that differ from the defaults (a
    checkpoint to continue is not a setting and is never saved)."""
    out = {}
    for f in params.setting_fields(type(config)):
        value = getattr(config, f.name)
        if value != params.default_of(f):
            out[f.name] = value
    return out


def save(game_id, algorithm, configs):
    """Save the non-default values of ``configs`` (config instances) for a game."""
    data = {'game': game_id, 'algorithm': algorithm, 'saved_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'values': {type(c).__name__: changed_values(c) for c in configs}}
    path = path_for(game_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(path)
    return data


def delete(game_id):
    path = path_for(game_id)
    if path.exists():
        path.unlink()


def values_for(preset, config_cls):
    """Saved {field: value} for one config class; unknown / invalid fields are dropped
    (the file may come from an older version), and so is a checkpoint path that
    older versions saved with the settings (``resume``)."""
    if not preset:
        return {}
    saved = preset.get('values', {}).get(config_cls.__name__, {})
    fields = {f.name: f for f in params.setting_fields(config_cls)}
    out = {}
    for name, value in saved.items():
        if name in fields:
            try:
                out[name] = params.parse_value(fields[name], value)
            except ValueError:
                pass
    return out


def build_config(preset, config_cls, overrides=None):
    """Config from defaults <- saved values <- ``overrides`` ({field: value})."""
    values = values_for(preset, config_cls)
    values.update(overrides or {})
    return params.from_dict(config_cls, values)


def delete_many(game_ids):
    for g in game_ids:
        delete(g)


def list_saved():
    """Game ids that have saved settings."""
    d = settings_dir()
    return sorted(p.stem for p in d.glob('*.json')) if d.is_dir() else []


def backup(game_ids):
    """Copy the saved settings of ``game_ids`` to .settings/backup/<time>/ (before overwriting)."""
    files = [path_for(g) for g in game_ids if path_for(g).exists()]
    if not files:
        return None
    target = settings_dir().parent / 'backup' / time.strftime('%Y%m%d-%H%M%S')
    target.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, target / f.name)
    return target


# ------------------------------------------------------------------ recommended
# Starting values instead of the paper defaults (see README, "Recommended
# settings", for the reasons). Only fields that differ from the defaults.
RECOMMENDED = {
    # discount < 1: a reward soon is worth more than the same reward later, so the agent goes for nearby
    # rewards instead of idling (0.99: 100 steps later counts 37%); epsilon: explore first
    'MFECConfig': {'discount': 0.99, 'epsilon_start': 1.0, 'epsilon_end': 0.005, 'epsilon_decay_steps': 10_000},
    # sticky actions 0 and "life loss ends the episode" are already the defaults: dying ends the
    # episode (no rewards after it), and MFEC updates its memory after every life
    'AtariConfig': {},
    # log: big rewards do not drown out small ones; death penalty on the same scale (10 ~ 4 pellets
    # of Ms. Pac-Man); no step reward: with episodes that end at a death it would favour dying sooner
    'RewardConfig': {'reward_transform': 'log', 'step_reward': 0.0, 'death_penalty': 10.0, 'death_penalty_decay': 0.94},
    'TrainerConfig': {'epochs': 250},   # 250 x 10,000 steps x 4 frames = 10M frames (NEC paper, Table 3)
}


def recommended_values(config_cls):
    """Recommended {field: value} for one config class (empty if nothing to change)."""
    return dict(RECOMMENDED.get(config_cls.__name__, {}))


def save_recommended(game_ids, algorithm='mfec'):
    """Save the recommended settings for every game in ``game_ids`` (existing
    saved settings are backed up first). Returns the backup folder or None."""
    from envs import AtariConfig, RewardConfig
    from rl import get_algorithm
    from .config import TrainerConfig
    folder = backup(game_ids)
    classes = [get_algorithm(algorithm).config_cls, AtariConfig, RewardConfig, TrainerConfig]
    for g in game_ids:
        save(g, algorithm, [build_config(None, cls, recommended_values(cls)) for cls in classes])
    return folder
