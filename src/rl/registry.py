"""Algorithm registry: the GUI and the CLI list algorithms from here."""
import dataclasses

_ALGORITHMS = {}


@dataclasses.dataclass(frozen=True)
class AlgorithmSpec:
    name: str            # id used on the command line, e.g. 'mfec'
    agent_cls: type      # subclass of rl.base.Agent
    config_cls: type     # dataclass declared with common.params.param
    title: str           # display name
    desc_ko: str
    desc_en: str
    reference: str = ''  # paper

    def description(self, lang='ko'):
        return self.desc_ko if lang == 'ko' else self.desc_en

    def make_agent(self, observation_shape, num_actions, config=None, seed=None):
        return self.agent_cls(observation_shape, num_actions,
                              config if config is not None else self.config_cls(), seed=seed)


def register_algorithm(name, *, config_cls, title, ko, en, reference=''):
    """Class decorator that registers an Agent subclass."""
    def decorator(agent_cls):
        if name in _ALGORITHMS:
            raise ValueError('algorithm %r is already registered' % name)
        agent_cls.algorithm_name = name
        _ALGORITHMS[name] = AlgorithmSpec(name, agent_cls, config_cls, title, ko, en, reference)
        return agent_cls
    return decorator


def get_algorithm(name):
    try:
        return _ALGORITHMS[name]
    except KeyError:
        raise KeyError('unknown algorithm %r (available: %s)' % (name, ', '.join(_ALGORITHMS)))


def list_algorithms():
    return list(_ALGORITHMS.values())
