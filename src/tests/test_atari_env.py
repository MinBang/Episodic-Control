import numpy as np
import pytest

from envs import AtariConfig, AtariEnv, RewardConfig, get_game, list_games


@pytest.fixture
def env():
    e = AtariEnv('MsPacman', AtariConfig(), seed=0)
    yield e
    e.close()


def test_catalog():
    games = list_games()
    assert len(games) > 100
    assert get_game('ms_pacman').env_id == 'MsPacman'
    assert get_game('Ms Pacman').env_id == get_game('MsPacman').env_id
    with pytest.raises(KeyError):
        get_game('not a game')


def test_observation_and_actions(env):
    obs, info = env.reset()
    assert obs.shape == (84, 84) and obs.dtype == np.uint8
    assert env.num_actions == 9 and env.action_meanings[0] == 'NOOP'
    obs, r, term, trunc, info = env.step(0)
    assert obs.shape == (84, 84)
    assert env.render_rgb().shape == (210, 160, 3)
    assert {'raw_reward', 'game_over', 'game_score', 'lives'} <= set(info)


def test_frame_skip(env):
    env.reset()
    before = env.ale.getEpisodeFrameNumber()
    env.step(0)
    assert env.ale.getEpisodeFrameNumber() - before == 4


def test_life_loss_ends_episode_but_game_continues(env):
    env.reset()
    rng = np.random.RandomState(0)
    for _ in range(5000):
        obs, r, term, trunc, info = env.step(rng.randint(env.num_actions))
        if term:
            break
    assert info['life_lost'] and not info['game_over']
    lives, score = info['lives'], info['game_score']
    env.reset()                                  # same game, not a new one
    assert env.ale.lives() == lives and env.game_score == score
    env.request_new_game()
    env.reset()
    assert env.ale.lives() == 3 and env.game_score == 0


def test_without_life_loss_terminal_a_game_is_one_episode(env):
    env.terminal_on_life_loss = False
    env.reset()
    rng = np.random.RandomState(0)
    for _ in range(20000):
        obs, r, term, trunc, info = env.step(rng.randint(env.num_actions))
        if term or trunc:
            break
    assert info['game_over'] and info['lives'] == 0


def test_reward_clipping():
    rng = np.random.RandomState(0)
    for transform in ('clip', 'raw'):
        e = AtariEnv('MsPacman', AtariConfig(), seed=0, reward_config=RewardConfig(reward_transform=transform))
        e.reset()
        for _ in range(300):
            obs, r, term, trunc, info = e.step(rng.randint(e.num_actions))
            if info['raw_reward'] > 1:
                assert r == (1.0 if transform == 'clip' else info['raw_reward'])
                break
            if term or trunc:
                e.reset()
        e.close()


def test_life_loss_and_step_rewards_reach_the_agent_not_the_score():
    rc = RewardConfig(life_loss_reward=-5.0, step_reward=-0.5)
    e = AtariEnv('MsPacman', AtariConfig(), seed=0, reward_config=rc)
    e.reset()
    rng = np.random.RandomState(0)
    for _ in range(5000):
        obs, r, term, trunc, info = e.step(rng.randint(e.num_actions))
        expected = min(max(info['raw_reward'], -1), 1) - 0.5 + (-5.0 if info['life_lost'] else 0.0)
        assert r == expected
        if info['life_lost']:
            break
    assert info['life_lost'] and r <= -5.5
    assert e.game_score >= 0                     # the score never includes the penalty
    e.close()


def test_choosing_actions():
    e = AtariEnv('MsPacman', AtariConfig(actions='noop, Up,RIGHT,LEFT,DOWN,UP'), seed=0)
    assert e.num_actions == 5 and e.action_meanings == ['NOOP', 'UP', 'RIGHT', 'LEFT', 'DOWN']
    assert e.all_action_meanings[5:] == ['UPRIGHT', 'UPLEFT', 'DOWNRIGHT', 'DOWNLEFT']
    e.reset()
    e.step(4)                                    # agent action 4 = DOWN
    e.close()
    with pytest.raises(ValueError, match='FIRE'):
        AtariEnv('MsPacman', AtariConfig(actions='UP,FIRE'), seed=0)


def test_same_seed_same_game():
    def play(seed):
        e = AtariEnv('MsPacman', AtariConfig(), seed=seed)
        frames = [e.reset()[0]]
        for a in [1, 2, 3, 4] * 20:
            frames.append(e.step(a)[0])
        e.close()
        return np.array(frames)
    assert np.array_equal(play(5), play(5))


def test_score_board_crop():
    from envs.hud import HUD_CROP, crop_rows
    assert crop_rows('MsPacman') == HUD_CROP['MsPacman'] and crop_rows('Riverraid') == (0, 0)
    assert crop_rows('MsPacman', 0, 0) == (0, 0) and crop_rows('MsPacman', 5, -1) == (5, HUD_CROP['MsPacman'][1])
    auto = AtariEnv('MsPacman', AtariConfig(), seed=0)
    paper = AtariEnv('MsPacman', AtariConfig(crop_top=0, crop_bottom=0), seed=0)
    assert auto.crop == HUD_CROP['MsPacman'] and paper.crop == (0, 0)
    a, _ = auto.reset()
    p, _ = paper.reset()
    assert a.shape == p.shape == (84, 84) and not np.array_equal(a, p)
    auto.close()
    paper.close()
    with pytest.raises(ValueError):
        AtariEnv('Pong', AtariConfig(crop_top=100, crop_bottom=100), seed=0)


def test_old_runs_are_continued_without_crop(tmp_path):
    import json
    from trainer import runs
    run_dir = tmp_path / 'old'
    run_dir.mkdir()
    (run_dir / 'config.json').write_text(json.dumps({'game': 'MsPacman', 'algorithm': 'mfec',
                                                     'env_config': {'frame_skip': 4}}))
    exp = runs.read_run(run_dir).experiment()
    assert (exp.env_config.crop_top, exp.env_config.crop_bottom) == (0, 0)


def test_restart_on_life_loss_plays_one_life_per_game():
    # "Life loss ends episode" off on purpose: the one-life mode ends the episode anyway
    rc = RewardConfig(reward_transform='raw', game_over_reward=-7.0)
    e = AtariEnv('MsPacman', AtariConfig(terminal_on_life_loss=False, restart_on_life_loss=True),
                 seed=0, reward_config=rc)
    e.reset()
    games = e.games_played
    rng = np.random.RandomState(0)
    for _ in range(5000):
        obs, r, term, trunc, info = e.step(rng.randint(e.num_actions))
        if term or trunc:
            break
    assert term and info['life_lost'] and info['game_over'] and info['lives'] == 2
    assert r == info['raw_reward'] - 7.0          # the lost life is the end of the game
    e.reset()                                     # a new game with all lives, not the same game
    assert e.ale.lives() == 3 and e.game_score == 0 and e.games_played == games + 1
    e.close()
