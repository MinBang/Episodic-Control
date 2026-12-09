"""Model-Free Episodic Control agent (Blundell et al., 2016, Algorithm 1).

Original author: frankhe. The results files / experiment folders that used to
live here moved to ``trainer``; this class only contains the algorithm.
"""
import dataclasses

import numpy as np

from ..base import Agent
from ..registry import register_algorithm
from .config import MFECConfig
from .embedding import make_embedding
from .qec_table import QECTable


@register_algorithm(
    'mfec', config_cls=MFECConfig, title='MFEC (Model-Free Episodic Control)',
    ko='행동별 kNN 버퍼에 (상태, 최대 return)을 저장하고, 처음 보는 상태는 k개 이웃 평균으로 추정한다. '
       '에피소드가 끝나면 거꾸로 return 을 계산해 Q 값을 max 로 갱신한다.',
    en='Stores (state, highest return) pairs in one kNN buffer per action and estimates unseen '
       'states by the mean of k neighbours. Returns are computed backward at the end of each episode.',
    reference='Blundell et al., Model-Free Episodic Control, arXiv:1606.04460 (2016)')
class MFECAgent(Agent):

    def __init__(self, observation_shape, num_actions, config=None, seed=None):
        config = config if config is not None else MFECConfig()
        super(MFECAgent, self).__init__(observation_shape, num_actions, config, seed)
        self.rng = np.random.RandomState(seed)
        self.embedding = make_embedding(config.projection, int(np.prod(self.observation_shape)),
                                        config.state_dim, self.rng)
        self.qec_table = QECTable(num_actions, config.state_dim, config.buffer_size, config.knn,
                                  index=config.knn_index, ef=config.approx_ef)

        self.training_steps = 0
        self.epsilon = config.epsilon_start
        self.acting_epsilon = self.epsilon       # epsilon of the last act() call
        self.last_q_values = None
        # memory statistics: how many (state, action) pairs were new, already
        # stored (identical screen + same action -> only the value is updated)
        # or replaced an old entry because the buffer was full
        self.memory_totals = {'inputs': 0, 'repeats': 0, 'added': 0, 'replaced': 0}
        self.last_update = None

        # trace of the current episode (projected states)
        self._states, self._actions, self._rewards, self._deaths = [], [], [], []
        self.death_penalty, self.death_penalty_decay = 0.0, 0.0   # see set_reward_shaping
        # projected state of the last observation passed to act()
        self._last_obs = None
        self._last_state = None

    # ------------------------------------------------------------------ acting
    def _project(self, observation):
        if observation is self._last_obs:
            return self._last_state
        return self.embedding(observation)

    def _epsilon(self):
        c = self.config
        if c.epsilon_decay_steps <= 0:
            return c.epsilon_start
        frac = min(1.0, self.training_steps / float(c.epsilon_decay_steps))
        return c.epsilon_start + frac * (c.epsilon_end - c.epsilon_start)

    def act(self, observation, training=True, epsilon=None):
        state = self._project(observation)
        self._last_obs, self._last_state = observation, state

        if epsilon is None:
            epsilon = self.epsilon if training else self.config.eval_epsilon
        self.acting_epsilon = epsilon
        if epsilon > 0 and self.rng.rand() < epsilon:
            self.last_q_values = None
            return int(self.rng.randint(self.num_actions))

        # a_t = argmax_a Q(s_t, a) (Algorithm 1, line 6). Ties are broken at
        # random: taking the first maximum would always choose action 0 while
        # all estimates are equal (empty buffers, all-zero returns).
        values = self.qec_table.estimate_all(state)
        self.last_q_values = values
        best = np.flatnonzero(values == values.max())
        return int(best[self.rng.randint(len(best))])

    # ---------------------------------------------------------------- learning
    def observe(self, observation, action, reward, next_observation,
                terminated, truncated, training=True, info=None):
        if not training:
            return
        self._states.append(self._project(observation))
        self._actions.append(int(action))
        self._rewards.append(float(reward))
        self._deaths.append(bool(info and info.get('life_lost')))
        self.training_steps += 1
        self.epsilon = self._epsilon()

    def end_episode(self, training=True):
        """Paper Algorithm 1, lines 9-11: R_t backward, then Eq. 1 for every t."""
        n = len(self._rewards)
        if training and n > 0:
            returns = np.empty(n)
            q_return = 0.0
            penalty = 0.0   # death penalty that fades going back in time (0 when switched off)
            for i in range(n - 1, -1, -1):
                q_return = q_return * self.config.discount + self._rewards[i]
                penalty *= self.death_penalty_decay
                if self._deaths[i]:
                    penalty += self.death_penalty
                returns[i] = q_return - penalty
            c = self.qec_table.update_batch(self._states, self._actions, returns)
            repeats = c['repeats_in_batch'] + c['matched']
            self.last_update = {'inputs': c['inputs'], 'repeats': repeats,
                                'added': c['added'], 'replaced': c['replaced']}
            for k, v in self.last_update.items():
                self.memory_totals[k] += v
        self._states, self._actions, self._rewards, self._deaths = [], [], [], []
        self._last_obs, self._last_state = None, None
        return dict(self.last_update or {}) if training else {}

    def set_reward_shaping(self, reward_config):
        """Death penalty applied backwards from each lost life: the step where the
        life is lost gets -P, k steps earlier -P * decay**k. Unlike a reward at
        the death (with discount 1 every earlier step would get the same -P and
        no decision would change), this only lowers the moments before a death."""
        self.death_penalty = float(getattr(reward_config, 'death_penalty', 0.0))
        self.death_penalty_decay = float(getattr(reward_config, 'death_penalty_decay', 0.0))

    # the memory was built with these; they cannot change for a stored agent
    FIXED_WHEN_CONTINUING = ('state_dim', 'buffer_size', 'projection')

    def update_config(self, config):
        """Continue with new parameters (k, discount, epsilon schedule ...)."""
        for name in self.FIXED_WHEN_CONTINUING:
            old, new = getattr(self.config, name), getattr(config, name)
            if old != new:
                raise ValueError('%s cannot change when continuing a trained agent (%r -> %r)' % (name, old, new))
        self.config = config
        self.qec_table.knn = config.knn
        self.qec_table.set_index(config.knn_index, config.approx_ef)   # rebuilds only if changed
        self.epsilon = self._epsilon()

    def stats(self):
        """Numbers for the GUI / logs.

        memory              stored (state, value) pairs, all actions
        memory_capacity     buffer_size x actions
        memory_per_action   stored pairs per action
        last_*              last episode: new / already stored / replaced pairs
        repeat_rate         share of visited (state, action) pairs that were
                            already in memory (paper Section 4.1 reports how
                            often states repeat, e.g. ~50% for Ms. Pac-Man)
        """
        sizes = self.qec_table.sizes()
        t = self.memory_totals
        last = self.last_update or {}
        return {'epsilon': self.epsilon,
                'eval_epsilon': self.config.eval_epsilon,
                'acting_epsilon': getattr(self, 'acting_epsilon', self.epsilon),
                'knn_index': self.qec_table.index_kind,
                'memory': int(sum(sizes)),
                'memory_capacity': int(self.config.buffer_size * self.num_actions),
                'memory_per_action': [int(s) for s in sizes],
                'last_added': last.get('added', 0),
                'last_repeats': last.get('repeats', 0),
                'last_replaced': last.get('replaced', 0),
                'repeat_rate': t['repeats'] / float(t['inputs']) if t['inputs'] else 0.0,
                'replaced_total': t['replaced']}

    def __getstate__(self):
        d = self.__dict__.copy()
        d['_last_obs'] = d['_last_state'] = None  # do not pickle the last frame
        return d

    def __setstate__(self, d):
        d.setdefault('memory_totals', {'inputs': 0, 'repeats': 0, 'added': 0, 'replaced': 0})
        d.setdefault('last_update', None)
        d.setdefault('_deaths', [])
        d.setdefault('death_penalty', 0.0)
        d.setdefault('death_penalty_decay', 0.0)
        self.__dict__.update(d)
        # agents saved by an older version: new config fields get their defaults
        for f in dataclasses.fields(MFECConfig):
            if not hasattr(self.config, f.name):
                setattr(self.config, f.name, f.default)
        self.qec_table.set_index(self.config.knn_index, self.config.approx_ef)
