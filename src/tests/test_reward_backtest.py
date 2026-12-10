"""The reward backtest computes the same returns as the agent and scores settings consistently."""
import dataclasses
import json

import numpy as np
import pytest

from envs.reward import RewardConfig, RewardShaper
from rl.episodic import MFECAgent, MFECConfig
from tools import reward_backtest as bt


def project_return(times, points, death, reward, discount):
    """Return of the first state from RewardShaper and MFECAgent.end_episode (one life = one episode)."""
    shaper = RewardShaper(reward)
    agent = MFECAgent((4, 4), 3, MFECConfig(buffer_size=16, discount=discount, state_dim=4), seed=0)
    agent.set_reward_shaping(reward)
    captured = {}

    def update_batch(states, actions, returns):
        captured['returns'] = np.array(returns)
        return dict(repeats_in_batch=0, matched=0, inputs=len(returns), added=0, replaced=0)
    agent.qec_table.update_batch = update_batch
    game = np.zeros(death + 1)
    np.add.at(game, times, points)
    for i in range(death + 1):
        lost = i == death
        agent.observe(np.zeros((4, 4)), 0, shaper(float(game[i]), life_lost=lost, game_over=lost), None,
                      lost, False, training=True, info={'life_lost': lost})
    agent.end_episode(training=True)
    return captured['returns'][0]


SETTINGS = [
    (RewardConfig(reward_transform='power', reward_power=0.75, death_penalty=10.0, death_penalty_decay=0.95), 0.99),
    (RewardConfig(reward_transform='power', reward_power=0.9, step_reward=2.8, death_penalty=10.0), 0.995),
    (RewardConfig(reward_transform='log', step_reward=-0.1, life_loss_reward=-3.0, game_over_reward=-2.0,
                  death_penalty=5.0, death_penalty_decay=0.0), 0.98),
    (RewardConfig(reward_transform='clip', reward_clip_min=-1.0, reward_clip_max=0.5, step_reward=0.05), 1.0),
    (RewardConfig(reward_transform='scale', reward_scale=0.1, death_penalty=20.0, death_penalty_decay=0.99), 0.999),
    (RewardConfig(reward_transform='raw'), 0.99),
    (RewardConfig(reward_transform='sign', step_reward=0.01), 0.995),
]


@pytest.mark.parametrize('reward,discount', SETTINGS)
def test_returns_match_the_reward_shaper_and_the_mfec_agent(reward, discount):
    bench = bt.Bench(seed=7, n_per_family=2, k=1)
    q = bench.returns(reward, discount)
    for i in range(len(bench.options)):
        o = bench.outcome(i, 0)
        if o.survives:
            rest = bench.pool[bench.picks[i, 0]]
            times = np.concatenate([o.t, rest.t + o.window])
            points = np.concatenate([o.p, rest.p])
            death = int(o.window + rest.death)
        else:
            times, points, death = o.t, o.p, int(o.death)
        expected = project_return(times, points, death, reward, discount)
        assert q[i] == pytest.approx(expected, rel=1e-9, abs=1e-9)


def test_truth_follows_the_goal_of_one_life_training():
    bench = bt.Bench(seed=3, n_per_family=30, k=3)
    by_key = {key: fi for fi, (key, _, _, _) in enumerate(bt.FAMILIES)}
    # the second action: dies later (F1), escapes (F2), stays safe (F6)
    for key in ('F1', 'F2', 'F6'):
        assert (bench.better[bench.family == by_key[key]] == 1).all(), key
    # the first action: same pellets sooner (F7), scoring briskly beats dawdling (F9)
    for key in ('F7', 'F9'):
        assert (bench.better[bench.family == by_key[key]] == 0).all(), key
    # ghost hunting is mostly worth the detour, but not always
    share = bench.better[bench.family == by_key['F3']].mean()
    assert 0.0 < share < 0.5


def test_grid_scores_agree_with_scoring_one_setting():
    variant = bt.Variant(dict(key='t', label='test', seeds=(5,), k=3), n_per_family=20)
    grid = bt.grid_scores(variant)
    ti = [name for name, _ in bt.GRID_TRANSFORMS].index('power 0.75')   # values are given for power 0.75
    for gi, li, si, pi in [(1, 1, 0, 2), (2, 3, 6, 4), (5, 0, 3, 7)]:
        reward = RewardConfig(reward_transform='power', reward_power=0.75, step_reward=bt.GRID_STEPS[si],
                              death_penalty=bt.GRID_PENALTIES[pi], death_penalty_decay=bt.GRID_DECAYS[li])
        single = variant.scores(reward, bt.GRID_DISCOUNTS[gi])
        assert np.allclose(grid[ti, gi, li, si, pi], single)
        assert ((single >= 0) & (single <= 1)).all()


def test_setting_text():
    s = bt.parse_setting('mine: reward_transform=power reward_power=0.9 discount=0.995 step_reward=2.8')
    assert s.name == 'mine' and s.discount == 0.995
    assert (s.reward.reward_transform, s.reward.reward_power, s.reward.step_reward) == ('power', 0.9, 2.8)
    assert bt.parse_setting('step_reward=1').reward.step_reward == 1.0
    with pytest.raises(ValueError):
        bt.parse_setting('x: not_a_field=1')
    with pytest.raises(ValueError):
        bt.parse_setting('x: reward_transform=clip reward_clip_min=2 reward_clip_max=1')


def test_command_scores_a_run_folder(tmp_path, capsys):
    run = tmp_path / 'MsPacman_mfec_test'
    run.mkdir()
    reward = dataclasses.asdict(RewardConfig(reward_transform='power', reward_power=0.75, step_reward=0.1,
                                             death_penalty=10.0, death_penalty_decay=0.95))
    (run / 'config.json').write_text(json.dumps(dict(
        game='MsPacman', algorithm='mfec', algo_config=dict(discount=0.99),
        env_config=dict(restart_on_life_loss=False), reward_config=reward)))
    out_json = tmp_path / 'result.json'
    assert bt.main(['--quick', '--n', '5', '--top', '2', '--run', str(run), '--json', str(out_json)]) == 0
    text = capsys.readouterr().out
    assert 'MsPacman_mfec_test' in text and 'not in one-life mode' in text
    result = json.loads(out_json.read_text())
    assert result['settings'][0]['describe'].startswith('power 0.75, discount 0.99, step 0.1')
    assert len(result['top']) == 2
