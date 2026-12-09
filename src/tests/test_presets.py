import argparse
import json

import pytest

from common import params
from envs import AtariConfig, RewardConfig
from rl.episodic import MFECConfig
from trainer import presets
from trainer.config import TrainerConfig


@pytest.fixture(autouse=True)
def settings_dir(tmp_path, monkeypatch):
    monkeypatch.setenv('EPISODIC_SETTINGS_DIR', str(tmp_path))
    return tmp_path


def test_save_stores_only_changed_values_and_loads_them(settings_dir):
    assert presets.load('MsPacman') is None and not presets.exists('MsPacman')
    configs = [MFECConfig(epsilon_start=1.0, epsilon_decay_steps=10000), AtariConfig(actions='NOOP,UP'),
               RewardConfig(life_loss_reward=-1.0), TrainerConfig()]
    presets.save('MsPacman', 'mfec', configs)
    data = json.loads((settings_dir / 'games' / 'MsPacman.json').read_text())
    assert data['algorithm'] == 'mfec'
    assert data['values']['MFECConfig'] == {'epsilon_start': 1.0, 'epsilon_decay_steps': 10000}
    assert data['values']['TrainerConfig'] == {}
    preset = presets.load('MsPacman')
    cfg = presets.build_config(preset, MFECConfig)
    assert cfg.epsilon_start == 1.0 and cfg.epsilon_decay_steps == 10000 and cfg.knn == 11   # rest = defaults
    assert presets.build_config(preset, AtariConfig).actions == 'NOOP,UP'
    assert presets.build_config(preset, MFECConfig, {'knn': 5}).knn == 5                       # overrides win
    presets.delete('MsPacman')
    assert presets.load('MsPacman') is None


def test_old_or_broken_files_do_not_break_loading(settings_dir):
    path = settings_dir / 'games' / 'Pong.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'values': {'MFECConfig': {'knn': 'abc', 'removed_field': 3, 'discount': 0.9}}}))
    assert presets.values_for(presets.load('Pong'), MFECConfig) == {'discount': 0.9}
    path.write_text('{not json')
    assert presets.load('Pong') is None


def test_cli_values_on_top_of_saved_values():
    parser = argparse.ArgumentParser()
    params.add_arguments(parser, MFECConfig)
    args = parser.parse_args(['--knn', '3'])
    cfg = params.config_from_args(MFECConfig, args, base={'knn': 7, 'epsilon_start': 1.0})
    assert cfg.knn == 3 and cfg.epsilon_start == 1.0


def test_recommended_for_all_games_with_backup(settings_dir):
    from envs import list_games
    presets.save('Qbert', 'mfec', [MFECConfig(knn=5)])                  # someone's own settings
    ids = [g.env_id for g in list_games()]
    folder = presets.save_recommended(ids)
    assert folder is not None and (folder / 'Qbert.json').exists()      # backed up before overwriting
    assert json.loads((folder / 'Qbert.json').read_text())['values']['MFECConfig'] == {'knn': 5}
    assert len(presets.list_saved()) == len(ids)
    p = presets.load('Qbert')
    mfec = presets.build_config(p, MFECConfig)
    assert (mfec.epsilon_start, mfec.epsilon_decay_steps, mfec.knn, mfec.discount) == (1.0, 10_000, 11, 0.99)
    reward = presets.build_config(p, RewardConfig)
    assert reward.reward_transform == presets.RECOMMENDED['RewardConfig']['reward_transform'] == 'log'
    assert (reward.death_penalty, reward.death_penalty_decay, reward.step_reward) == (10.0, 0.94, 0.0)
    assert presets.build_config(p, AtariConfig).terminal_on_life_loss
    assert presets.build_config(p, TrainerConfig).epochs == 250
    presets.delete_many(['Qbert', 'Pong'])
    assert 'Qbert' not in presets.list_saved() and len(presets.list_saved()) == len(ids) - 2
