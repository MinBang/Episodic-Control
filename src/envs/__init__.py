"""Environments. Only Atari (gymnasium + ale-py) for now."""
from .config import AtariConfig
from .reward import RewardConfig, RewardShaper
from .atari import AtariEnv
from .catalog import GameInfo, get_game, list_games

__all__ = ['AtariConfig', 'RewardConfig', 'RewardShaper', 'AtariEnv', 'GameInfo', 'get_game', 'list_games',
           'make_env']


def make_env(game_id, config=None, seed=None, reward_config=None):
    return AtariEnv(game_id, config or AtariConfig(), seed=seed, reward_config=reward_config)
