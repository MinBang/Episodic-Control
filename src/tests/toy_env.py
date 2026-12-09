"""Tiny deterministic environment for fast tests (no Atari needed)."""
import numpy as np


class ChainEnv(object):
    """Positions 0..n-1, start in the middle. Action 1 moves right, 0 left.
    Reaching the right end gives reward 1 and ends the episode."""

    def __init__(self, n=7, max_steps=30):
        self.n, self.max_steps = n, max_steps
        self.num_actions = 2
        self.observation_shape = (n,)
        self.game_id = 'Chain'

    def _obs(self):
        o = np.zeros(self.n, dtype=np.uint8)
        o[self.pos] = 255
        return o

    def reset(self):
        self.pos, self.t = self.n // 2, 0
        return self._obs(), {'game_score': 0.0}

    def step(self, action):
        self.t += 1
        self.pos = max(0, min(self.n - 1, self.pos + (1 if action == 1 else -1)))
        done = self.pos == self.n - 1
        reward = 1.0 if done else 0.0
        truncated = not done and self.t >= self.max_steps
        return self._obs(), reward, done, truncated, {'raw_reward': reward, 'game_over': done or truncated,
                                                      'game_score': reward}

    def render_rgb(self):
        return np.zeros((4, self.n, 3), dtype=np.uint8)

    def close(self):
        pass
