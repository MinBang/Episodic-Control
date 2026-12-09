import argparse

import pytest

from common import params
from envs import AtariConfig, RewardConfig
from gui.config import DisplayConfig
from rl import list_algorithms
from trainer.config import TrainerConfig

ALL_CONFIGS = [a.config_cls for a in list_algorithms()] + [AtariConfig, RewardConfig, TrainerConfig, DisplayConfig]


@pytest.mark.parametrize('cls', ALL_CONFIGS)
def test_every_field_is_documented_and_defaults_are_valid(cls):
    for f in params.fields_of(cls):
        assert f.metadata.get('desc_ko') and f.metadata.get('desc_en'), f.name
        assert f.metadata.get('name_ko') and f.metadata.get('name_en'), f.name   # shown as '한글 이름 (변수명)'
        assert f.metadata.get('source') in (params.PAPER, params.ORIGINAL, params.REIMPL, params.OPTION)
    params.validate(cls())


@pytest.mark.parametrize('algorithm', [a.config_cls for a in list_algorithms()])
def test_field_names_are_unique_across_configs(algorithm):
    # they become command line options (only the chosen algorithm's), so they must not collide
    names = [f.name for cls in (algorithm, AtariConfig, RewardConfig, TrainerConfig, DisplayConfig)
             for f in params.fields_of(cls)]
    assert len(names) == len(set(names))


def test_paper_defaults():
    from rl.episodic import MFECConfig
    c, e = MFECConfig(), AtariConfig()
    assert (c.knn, c.discount, c.buffer_size, c.state_dim) == (11, 1.0, 1_000_000, 64)
    assert c.epsilon_start == c.epsilon_end == 0.005 and c.epsilon_decay_steps == 0
    assert (e.frame_skip, e.screen_size, e.noop_max) == (4, 84, 30)


def test_parse_values():
    f = {f.name: f for f in params.fields_of(TrainerConfig)}
    assert params.parse_value(f['epochs'], '1_000') == 1000
    assert params.parse_value(f['epochs'], '2,000') == 2000
    with pytest.raises(ValueError):
        params.parse_value(f['epochs'], '1.5')
    with pytest.raises(ValueError):
        params.parse_value(f['epochs'], '0')          # minimum 1
    b = {f.name: f for f in params.fields_of(AtariConfig)}['terminal_on_life_loss']
    assert params.parse_value(b, 'false') is False and params.parse_value(b, 'Yes') is True
    with pytest.raises(ValueError):
        params.parse_value(b, 'maybe')


def test_from_dict_and_cli():
    cfg = params.from_dict(TrainerConfig, {'epochs': '3', 'seed': 7})
    assert cfg.epochs == 3 and cfg.seed == 7 and cfg.steps_per_epoch == 10000
    with pytest.raises(ValueError):
        params.from_dict(TrainerConfig, {'nope': 1})
    parser = argparse.ArgumentParser()
    params.add_arguments(parser, AtariConfig)
    args = parser.parse_args(['--terminal-on-life-loss', 'false', '--frame-skip', '2'])
    cfg = params.config_from_args(AtariConfig, args)
    assert cfg.terminal_on_life_loss is False and cfg.frame_skip == 2 and cfg.noop_max == 30 and cfg.actions == ''
