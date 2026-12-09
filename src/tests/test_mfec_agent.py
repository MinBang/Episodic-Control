import numpy as np
import pytest

from rl import Agent, get_algorithm, list_algorithms
from rl.episodic import MFECAgent, MFECConfig

from .toy_env import ChainEnv


def run_episode(env, agent, training=True):
    obs, _ = env.reset()
    total = 0.0
    while True:
        a = agent.act(obs, training)
        nxt, r, term, trunc, _ = env.step(a)
        agent.observe(obs, a, r, nxt, term, trunc, training)
        total += r
        if term or trunc:
            break
        obs = nxt
    agent.end_episode(training)
    return total


def test_registered():
    spec = get_algorithm('mfec')
    assert spec.agent_cls is MFECAgent and spec.config_cls is MFECConfig
    assert 'mfec' in [a.name for a in list_algorithms()]
    agent = spec.make_agent((3,), 2, seed=0)
    assert isinstance(agent, Agent) and agent.algorithm_name == 'mfec'


def test_returns_are_computed_backward_with_discount():
    agent = MFECAgent((4,), 2, MFECConfig(discount=0.5, buffer_size=100, knn=1), seed=0)
    obs = [np.eye(4, dtype=np.uint8)[i] * 255 for i in range(4)]
    for i, r in enumerate([1.0, 0.0, 4.0]):
        agent.act(obs[i])
        agent.observe(obs[i], 0, r, obs[i + 1], i == 2, False)
    agent.end_episode()
    # R_2 = 4, R_1 = 0 + 0.5*4 = 2, R_0 = 1 + 0.5*2 = 2
    for i, expected in enumerate([2.0, 2.0, 4.0]):
        assert agent.qec_table.estimate(agent.embedding(obs[i]), 0) == pytest.approx(expected)


def test_learns_the_chain():
    env = ChainEnv()
    agent = MFECAgent(env.observation_shape, env.num_actions,
                      MFECConfig(buffer_size=1000, knn=1, discount=0.9,
                                 epsilon_start=1.0, epsilon_end=0.0, epsilon_decay_steps=300), seed=0)
    for _ in range(60):
        run_episode(env, agent)
    assert run_episode(env, agent, training=False) == 1.0
    agent.config.eval_epsilon = 0.0
    obs, _ = env.reset()
    steps = 0
    while True:   # greedy policy walks straight to the goal
        obs, r, term, trunc, _ = env.step(agent.act(obs, training=False))
        steps += 1
        if term or trunc:
            break
    assert r == 1.0 and steps == env.n - 1 - env.n // 2


def test_test_phase_does_not_learn():
    env = ChainEnv()
    agent = MFECAgent(env.observation_shape, env.num_actions, MFECConfig(buffer_size=100), seed=0)
    run_episode(env, agent, training=False)
    assert sum(agent.qec_table.sizes()) == 0 and agent.training_steps == 0


def test_epsilon_schedule():
    agent = MFECAgent((2,), 2, MFECConfig(epsilon_start=1.0, epsilon_end=0.1, epsilon_decay_steps=10,
                                          buffer_size=10), seed=0)
    o = np.zeros(2, np.uint8)
    for _ in range(5):
        agent.observe(o, 0, 0.0, o, False, False)
    assert agent.epsilon == pytest.approx(0.55)
    for _ in range(20):
        agent.observe(o, 0, 0.0, o, False, False)
    assert agent.epsilon == pytest.approx(0.1)
    assert MFECAgent((2,), 2, MFECConfig(), seed=0).epsilon == 0.005   # paper: fixed


def test_ties_are_broken_at_random():
    agent = MFECAgent((3,), 4, MFECConfig(epsilon_start=0.0, buffer_size=10), seed=0)
    actions = {agent.act(np.zeros(3, np.uint8)) for _ in range(50)}   # all estimates are 0
    assert actions == {0, 1, 2, 3}


def test_save_and_load(tmp_path):
    env = ChainEnv()
    agent = MFECAgent(env.observation_shape, env.num_actions, MFECConfig(buffer_size=1000), seed=0)
    for _ in range(5):
        run_episode(env, agent)
    path = tmp_path / 'agent.pkl'
    agent.save(path)
    loaded = Agent.load(path)
    o = env.reset()[0]
    s = agent.embedding(o)
    assert np.allclose(loaded.qec_table.estimate_all(s), agent.qec_table.estimate_all(s))
    assert loaded.training_steps == agent.training_steps


def test_memory_statistics():
    agent = MFECAgent((4,), 2, MFECConfig(buffer_size=3, knn=1), seed=0)
    obs = [np.eye(4, dtype=np.uint8)[i] * 255 for i in range(4)]

    def episode(steps):
        for o, a in steps:
            agent.act(o)
            agent.observe(o, a, 1.0, o, False, False)
        return agent.end_episode()

    c = episode([(obs[0], 0), (obs[1], 0), (obs[0], 0), (obs[0], 1)])
    # obs0 twice with action 0 -> stored once; obs0 with action 1 -> other buffer
    assert c == {'inputs': 4, 'repeats': 1, 'added': 3, 'replaced': 0}
    st = agent.stats()
    assert st['memory'] == 3 and st['memory_per_action'] == [2, 1] and st['memory_capacity'] == 6
    c = episode([(obs[1], 0), (obs[2], 0), (obs[3], 0)])   # obs1 again; buffer 0 holds 3 -> one replaced
    assert c == {'inputs': 3, 'repeats': 1, 'added': 2, 'replaced': 1}
    st = agent.stats()
    assert st['memory_per_action'] == [3, 1]
    assert st['repeat_rate'] == pytest.approx(2 / 7.0)


def test_switching_the_index_when_continuing():
    env = ChainEnv()
    agent = MFECAgent(env.observation_shape, env.num_actions, MFECConfig(buffer_size=1000, knn_index='exact'), seed=0)
    for _ in range(5):
        run_episode(env, agent)
    s = agent.embedding(env.reset()[0])
    before = agent.qec_table.estimate_all(s)
    agent.update_config(MFECConfig(buffer_size=1000, knn_index='approx'))
    assert np.allclose(agent.qec_table.estimate_all(s), before)          # same memory, rebuilt index


def test_epsilon_zero_always_takes_the_best_action():
    agent = MFECAgent((3,), 4, MFECConfig(buffer_size=100, knn=1, epsilon_start=1.0, eval_epsilon=0.5), seed=0)
    o = np.array([255, 0, 0], np.uint8)
    agent.qec_table.update(agent.embedding(o), 2, 10.0)        # action 2 is clearly best
    assert {agent.act(o, training=False, epsilon=0.0) for _ in range(200)} == {2}
    assert agent.stats()['acting_epsilon'] == 0.0
    assert len({agent.act(o, training=True) for _ in range(200)}) > 1   # epsilon 1.0 explores
    assert agent.stats()['acting_epsilon'] == 1.0


def test_death_penalty_fades_backwards_from_each_lost_life():
    from envs import RewardConfig
    agent = MFECAgent((6,), 1, MFECConfig(buffer_size=100, knn=1), seed=0)
    agent.set_reward_shaping(RewardConfig(death_penalty=8.0, death_penalty_decay=0.5))
    obs = [np.eye(6, dtype=np.uint8)[i] * 255 for i in range(6)]
    rewards = [1.0, 0.0, 0.0, 2.0, 0.0, 0.0]
    deaths = [False, False, True, False, False, True]       # two lives lost in one episode
    for i in range(6):
        agent.act(obs[i])
        agent.observe(obs[i], 0, rewards[i], obs[i], False, False, info={'life_lost': deaths[i]})
    agent.end_episode()
    value = [agent.qec_table.estimate(agent.embedding(o), 0) for o in obs]
    # plain returns (discount 1): 3, 2, 2, 2, 0, 0; penalties going back from step 5 and step 2:
    # step5 8, step4 4, step3 2, step2 1+8=9, step1 4.5, step0 2.25
    assert value == pytest.approx([3 - 2.25, 2 - 4.5, 2 - 9, 2 - 2, 0 - 4, 0 - 8])


def test_no_death_no_penalty():
    from envs import RewardConfig
    agent = MFECAgent((3,), 1, MFECConfig(buffer_size=10, knn=1), seed=0)
    agent.set_reward_shaping(RewardConfig(death_penalty=5.0))
    o = np.array([255, 0, 0], np.uint8)
    agent.act(o)
    agent.observe(o, 0, 1.0, o, False, True, info={'life_lost': False})   # time limit, no death
    agent.end_episode()
    assert agent.qec_table.estimate(agent.embedding(o), 0) == 1.0
