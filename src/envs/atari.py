"""Atari environment with the preprocessing of the paper / DQN.

Built on gymnasium's ``ALE/<Game>-v5`` (ale-py, ROMs included) with
``frameskip=1``; frame skipping, max-pooling and resizing are done here so
that the behaviour matches the original ``ale_experiment.py``:

* each action is repeated ``frame_skip`` frames and the rewards are summed
* the observation is the pixel-wise max of the last two grayscale frames,
  resized to ``screen_size`` x ``screen_size`` (bilinear)
* a new game starts with 0..``noop_max`` random NOOP frames
* with ``terminal_on_life_loss`` a lost life ends the episode, but the next
  ``reset()`` continues the same game (gymnasium's AtariPreprocessing would
  restart the whole game instead)
* with ``restart_on_life_loss`` a lost life ends the episode *and* the game:
  the next ``reset()`` starts a new game with all lives (learning to play
  with one life); ``info['game_over']`` is True at that step

Original ale_experiment.py author: Nathan Sprague.
"""
import numpy as np

from .config import AtariConfig
from .hud import crop_rows
from .preprocessing import resize
from .reward import RewardConfig, RewardShaper


def make_gym_env(game_id, config, render_mode=None):
    import gymnasium as gym
    import ale_py
    gym.register_envs(ale_py)
    return gym.make('ALE/%s-v5' % game_id,
                    obs_type='grayscale',
                    frameskip=1,
                    repeat_action_probability=config.repeat_action_probability,
                    full_action_space=False,
                    max_num_frames_per_episode=config.max_episode_frames,
                    render_mode=render_mode)


def select_actions(all_names, spec, game_id=''):
    """Indices of the actions named in ``spec`` ('NOOP,UP,...'; empty = all)."""
    names = [n.strip().upper() for n in (spec or '').split(',') if n.strip()]
    if not names:
        return list(range(len(all_names)))
    unknown = [n for n in names if n not in all_names]
    if unknown:
        raise ValueError('%s has no action(s) %s; available: %s'
                         % (game_id or 'this game', ', '.join(unknown), ', '.join(all_names)))
    out = []
    for n in names:
        i = all_names.index(n)
        if i not in out:
            out.append(i)
    return out


class AtariEnv(object):
    """gymnasium-style API: ``reset() -> (obs, info)``,
    ``step(a) -> (obs, reward, terminated, truncated, info)``.

    ``reward`` is what the agent learns from (see envs/reward.py: clipped by
    default, plus optional step / life-loss / game-over rewards);
    ``info['raw_reward']`` is the unchanged game reward. Agent actions 0..num_actions-1 are the actions
    chosen with ``config.actions`` (default: the ALE minimal action set).
    ``info['game_over']`` is True when the whole game ended (not only a life;
    with ``restart_on_life_loss`` a lost life ends the game).
    """

    def __init__(self, game_id, config=None, seed=None, reward_config=None):
        self.game_id = game_id
        self.config = config or AtariConfig()
        self.reward_config = reward_config or RewardConfig()
        self.reward_fn = RewardShaper(self.reward_config)
        self.seed = seed
        self.rng = np.random.RandomState(seed)

        self._env = make_gym_env(game_id, self.config)
        self.ale = self._env.unwrapped.ale
        # the agent's actions 0..n-1 -> actions of the gym env (ALE minimal action set)
        all_names = list(self._env.unwrapped.get_action_meanings())
        self._action_map = select_actions(all_names, self.config.actions, game_id)
        self.num_actions = len(self._action_map)
        self.action_meanings = [all_names[i] for i in self._action_map]
        self.all_action_meanings = all_names
        self._noop = all_names.index('NOOP') if 'NOOP' in all_names else 0
        size = self.config.screen_size
        self.observation_shape = (size, size)
        # can be switched off for test phases (the original did that)
        self.terminal_on_life_loss = self.config.terminal_on_life_loss
        self.restart_on_life_loss = self.config.restart_on_life_loss

        height, width = self.ale.getScreenDims()  # ale_py returns (height, width)
        self._frames = np.zeros((2, height, width), dtype=np.uint8)
        # score board / lives rows cut off before the rescale (-1 = per game, see envs/hud.py)
        self.crop = crop_rows(game_id, self.config.crop_top, self.config.crop_bottom)
        if height - sum(self.crop) < 40:
            raise ValueError('crop_top + crop_bottom leave only %d of %d rows' % (height - sum(self.crop), height))
        self._frame_count = 0
        self._needs_reset = True
        self._first_reset = True
        self._lives = 0
        self.game_score = 0.0
        self.games_played = 0

    # ------------------------------------------------------------------ frames
    def _frame(self, action):
        obs, reward, terminated, truncated, info = self._env.step(action)
        self._frames[self._frame_count % 2] = obs
        self._frame_count += 1
        return reward, terminated, truncated

    def _observation(self):
        pooled = np.maximum(self._frames[0], self._frames[1])
        top, bottom = self.crop
        if top or bottom:
            pooled = pooled[top:pooled.shape[0] - bottom]
        size = self.config.screen_size
        return resize(pooled, (size, size))

    # --------------------------------------------------------------------- api
    def reset(self):
        """Start an episode. A new game is started only if the last one ended;
        after a lost life the same game continues."""
        if self._needs_reset:
            self._start_new_game()
        # fill the max-pool buffer (the original did two NOOP frames here too)
        for _ in range(2):
            _, terminated, truncated = self._frame(self._noop)
            if terminated or truncated:
                self._start_new_game()
        self._lives = self.ale.lives()
        return self._observation(), self._info(0.0, False, False)

    def _start_new_game(self):
        if self._first_reset:
            self._env.reset(seed=self.seed)
            self._first_reset = False
        else:
            self._env.reset()
        for _ in range(self.rng.randint(0, self.config.noop_max + 1)):
            _, terminated, truncated = self._frame(self._noop)
            if terminated or truncated:
                self._env.reset()
        self._needs_reset = False
        self.game_score = 0.0
        self.games_played += 1

    def step(self, action):
        gym_action = self._action_map[action]
        raw_reward = 0.0
        terminated = truncated = False
        for _ in range(self.config.frame_skip):
            r, terminated, truncated = self._frame(gym_action)
            raw_reward += r
            if terminated or truncated:
                break

        lives = self.ale.lives()
        life_lost = lives < self._lives
        self._lives = lives
        # one-life mode: the lost life is the end of the game (the next reset starts a new one)
        one_life_over = life_lost and self.restart_on_life_loss
        game_over = bool(terminated or truncated or one_life_over)
        self._needs_reset = game_over
        self.game_score += raw_reward

        done = bool(terminated or (life_lost and (self.terminal_on_life_loss or self.restart_on_life_loss)))
        reward = self.reward_fn(raw_reward, life_lost=life_lost, game_over=bool(terminated or one_life_over))
        return (self._observation(), reward, done, bool(truncated and not done),
                self._info(raw_reward, life_lost, game_over))

    def _info(self, raw_reward, life_lost, game_over):
        return {'raw_reward': float(raw_reward), 'lives': self._lives, 'life_lost': life_lost,
                'game_over': game_over, 'game_score': self.game_score,
                'games_played': self.games_played}

    def request_new_game(self):
        """Make the next reset() start a new game even if the current one
        is still running (e.g. after a lost life)."""
        self._needs_reset = True

    def render_rgb(self):
        """Current screen as an RGB uint8 array (height, width, 3)."""
        return self.ale.getScreenRGB()

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None
            self.ale = None
