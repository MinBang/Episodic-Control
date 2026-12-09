"""Interface every algorithm in ``rl`` implements.

The trainer drives an agent like this::

    obs, info = env.reset()
    while True:
        action = agent.act(obs, training)
        next_obs, reward, terminated, truncated, info = env.step(action)
        agent.observe(obs, action, reward, next_obs, terminated, truncated, training)
        if terminated or truncated:
            break
        obs = next_obs
    agent.end_episode(training)

Agents only see numpy observations and integer actions, never the
environment itself, so they do not depend on Atari or gymnasium.
"""
import abc
import pickle


class Agent(abc.ABC):
    #: set by ``@register_algorithm``
    algorithm_name = None

    def __init__(self, observation_shape, num_actions, config, seed=None):
        self.observation_shape = tuple(observation_shape)
        self.num_actions = int(num_actions)
        self.config = config
        self.seed = seed

    @abc.abstractmethod
    def act(self, observation, training=True, epsilon=None):
        """Return the action (int in [0, num_actions)) for ``observation``.
        ``epsilon`` overrides the agent's own exploration rate (e.g. 0 for a
        greedy demo of a trained agent)."""

    @abc.abstractmethod
    def observe(self, observation, action, reward, next_observation,
                terminated, truncated, training=True, info=None):
        """Record one transition. ``reward`` is the reward the agent learns from
        (already clipped if the environment clips). ``info`` is the env's info
        dict (e.g. ``life_lost``); agents may ignore it."""

    def set_reward_shaping(self, reward_config):
        """Optional: reward settings that are applied when returns are computed
        (e.g. a death penalty that fades backwards in time). Default: ignored."""

    def end_episode(self, training=True):
        """Called once after each episode. Returns a dict of statistics."""
        return {}

    def update_config(self, config):
        """Use new parameters when a stored agent continues (e.g. another epsilon).
        Agents override this to allow changes; by default only an identical
        config is accepted."""
        if config != self.config:
            raise ValueError('%s cannot change its parameters when continuing' % type(self).__name__)

    def stats(self):
        """Small dict of numbers shown in the GUI / logs (e.g. epsilon)."""
        return {}

    # ------------------------------------------------------------ persistence
    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            agent = pickle.load(f)
        if not isinstance(agent, Agent):
            raise TypeError('%s does not contain an Agent' % path)
        return agent
