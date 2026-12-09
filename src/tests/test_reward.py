import math

import pytest

from common import params
from envs import RewardConfig, RewardShaper


def shaper(**kw):
    return RewardShaper(RewardConfig(**kw))


def test_default_is_clipping_to_plus_minus_one():
    s = shaper()
    assert [s(r) for r in (0, 10, 1600, -3)] == [0.0, 1.0, 1.0, -1.0]


def test_transforms():
    assert shaper(reward_transform='raw')(1600) == 1600
    assert shaper(reward_transform='sign')(0.3) == 1.0 and shaper(reward_transform='sign')(-7) == -1.0
    assert shaper(reward_transform='scale', reward_scale=0.01)(200) == pytest.approx(2.0)
    assert shaper(reward_transform='log')(200) == pytest.approx(math.log(201))
    assert shaper(reward_transform='log')(-200) == pytest.approx(-math.log(201))
    assert shaper(reward_transform='clip', reward_clip_min=0, reward_clip_max=5)(200) == 5.0
    # log keeps the order of rewards but squeezes them
    log = shaper(reward_transform='log')
    assert log(10) < log(200) < log(1600) and log(1600) / log(10) < 4


def test_extra_rewards():
    s = shaper(step_reward=-0.01, life_loss_reward=-1, game_over_reward=-10)
    assert s(0) == pytest.approx(-0.01)
    assert s(1, life_lost=True) == pytest.approx(1 - 0.01 - 1)
    assert s(0, life_lost=True, game_over=True) == pytest.approx(-11.01)


def test_clip_bounds_are_checked():
    with pytest.raises(ValueError):
        params.validate(RewardConfig(reward_clip_min=2, reward_clip_max=1))
    params.validate(RewardConfig(reward_transform='raw', reward_clip_min=2, reward_clip_max=1))  # not used


def test_power_squeezes_large_rewards_less_than_log():
    p = shaper(reward_transform='power', reward_power=0.75)
    assert p(10) == pytest.approx(10 ** 0.75) and p(-200) == pytest.approx(-(200 ** 0.75)) and p(0) == 0.0
    assert shaper(reward_transform='power', reward_power=1.0)(1600) == pytest.approx(1600)    # exponent 1 = raw
    log = shaper(reward_transform='log')
    assert p(1600) / p(10) > log(1600) / log(10)                     # big rewards keep more of their weight
    assert p(10) < p(50) < p(200) < p(1600)                           # order kept
