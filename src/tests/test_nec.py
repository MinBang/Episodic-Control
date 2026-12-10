"""Neural Episodic Control: DND, replay, N-step targets, learning, persistence."""
import pickle

import numpy as np
import pytest

pytest.importorskip('torch')

from rl import Agent, get_algorithm, list_algorithms  # noqa: E402
from rl.episodic.qec_table import hnswlib_available  # noqa: E402
from rl.nec import DND, FrameReplay, NECAgent, NECConfig, n_step_targets  # noqa: E402
from rl.nec.dnd import kernel_weights  # noqa: E402

from .test_mfec_agent import run_episode  # noqa: E402
from .toy_env import ChainEnv  # noqa: E402

INDEXES = ['exact'] + (['approx'] if hnswlib_available() else [])


def small(**kw):
    """A tiny NEC for the toy environments (CPU, exact kNN)."""
    base = dict(key_size=8, knn=3, dnd_size=500, replay_size=2000, batch_size=16, update_every=1,
                learn_start=50, n_step=5, discount=0.9, learning_rate=1e-3, frame_history=1,
                epsilon_start=1.0, epsilon_end=0.05, epsilon_decay_start=0, epsilon_decay_steps=300,
                knn_index='exact', device='cpu', cpu_threads=1)
    base.update(kw)
    return NECConfig(**base)


def test_registered():
    spec = get_algorithm('nec')
    assert spec.agent_cls is NECAgent and spec.config_cls is NECConfig
    assert [a.name for a in list_algorithms()][:2] == ['mfec', 'nec']
    agent = spec.make_agent((3,), 2, small(), seed=0)
    assert isinstance(agent, Agent) and agent.algorithm_name == 'nec'


def test_paper_values_are_the_defaults():
    c = NECConfig()
    assert (c.knn, c.kernel_delta, c.dnd_size, c.discount, c.n_step) == (50, 1e-3, 500_000, 0.99, 100)
    assert (c.replay_size, c.batch_size, c.update_every, c.frame_history) == (100_000, 32, 4, 4)
    assert (c.alpha, c.learning_rate, c.key_size, c.epsilon_end) == (0.1, 7.92e-6, 128, 0.001)


def test_n_step_targets_match_the_definition():
    rng = np.random.RandomState(0)
    r, q = rng.randint(0, 5, 23).astype(float), rng.rand(23) * 10
    for n in (1, 3, 7, 30):
        brute = [sum(0.9 ** j * r[t + j] for j in range(min(n, 23 - t))) + (0.9 ** n * q[t + n] if t + n < 23 else 0)
                 for t in range(23)]
        assert np.allclose(n_step_targets(r, q, 0.9, n), brute)


@pytest.mark.parametrize('index', INDEXES)
def test_dnd_lookup_write_and_lru(index):
    d = DND(4, 2, index)
    assert d.lookup(np.zeros(2), 3, 1e-3)[0] == 0.0                     # empty: 0
    c = d.write([[0, 0], [1, 0], [0, 1]], [1.0, 2.0, 3.0], alpha=0.5)
    assert c['added'] == 3 and len(d) == 3
    keys = np.array([[0, 0], [1, 0], [0, 1]], np.float64)
    w = kernel_weights(np.array([0.2, 0.1]), keys, 1e-3)                # paper Eq. 2 / 5
    assert d.lookup([0.2, 0.1], 3, 1e-3)[0] == pytest.approx((w * [1, 2, 3]).sum(), rel=1e-5)
    c = d.write([[1, 0]], [4.0], alpha=0.5)                             # stored key: Q += alpha (R - Q)
    assert c['matched'] == 1 and c['added'] == 0 and d.values[d.find(np.float32([1, 0]))] == pytest.approx(3.0)
    c = d.write([[5, 5], [5, 5]], [10.0, 20.0], alpha=0.5)              # same key twice: append, then update
    assert c['repeats_in_batch'] == 1 and c['added'] == 1
    assert d.values[d.find(np.float32([5, 5]))] == pytest.approx(15.0)
    d.neighbours([[0, 0]], 1)                                            # used as neighbours: kept
    d.neighbours([[0, 1]], 1)
    c = d.write([[9, 9]], [7.0], alpha=0.5)                             # full: the least recently used goes
    assert c['replaced'] == 1 and d.find(np.float32([1, 0])) is None and d.find(np.float32([9, 9])) is not None


def test_dnd_gradient_steps_move_keys_and_values():
    d = DND(8, 2, 'exact')
    d.write([[0, 0], [3, 3]], [1.0, 2.0], alpha=0.1)
    row = d.find(np.float32([0, 0]))
    d.apply_gradients([row, row], [[1, 0], [1, 0]], [1.0, 1.0], lr=0.01, decay=0.95, eps=0.01)
    assert d.states[row][0] < 0 and d.states[row][1] == 0 and d.values[row] < 1.0     # against the gradient
    assert d.find(np.float32([0, 0])) is None and d.find(d.states[row].copy()) == row  # the hash follows the key


def test_replay_stacks_frames_and_skips_overwritten_ones():
    r = FrameReplay(6, (2,), history=3)
    frame = lambda i: np.full(2, i, np.uint8)                           # noqa: E731
    r.add_episode([frame(i) for i in (1, 2, 3, 4)], [0, 1, 0, 1], [1, 2, 3, 4])
    s, a, t = r.sample(50, np.random.RandomState(0))
    assert all(list(x[:, 0]) in ([1, 1, 1], [1, 1, 2], [1, 2, 3], [2, 3, 4]) for x in s)   # first frame repeated
    r.add_episode([frame(i) for i in (11, 12, 13, 14)], [0] * 4, [0] * 4)                    # wraps around
    s, _, _ = r.sample(200, np.random.RandomState(1))
    seen = {tuple(x[:, 0]) for x in s}
    assert seen == {(11, 11, 11), (11, 11, 12), (11, 12, 13), (12, 13, 14)}   # rows of 3 and 4 lost frames 1, 2


def test_learns_the_chain():
    env = ChainEnv()
    agent = NECAgent(env.observation_shape, env.num_actions, small(), seed=0)
    for _ in range(80):
        run_episode(env, agent)
    assert agent.updates > 0 and agent.stats()['loss'] is not None
    returns = [run_episode(env, agent, training=False) for _ in range(5)]
    assert np.mean(returns) == 1.0                                       # always reaches the right end
    q = agent.q_values(agent.embed(env.reset()[0][None, None])[0])
    assert q[1] > q[0]                                                   # right is worth more than left


def test_test_phase_does_not_learn():
    env = ChainEnv()
    agent = NECAgent(env.observation_shape, env.num_actions, small(), seed=0)
    run_episode(env, agent, training=False)
    assert agent.stats()['memory'] == 0 and len(agent.replay) == 0 and agent.training_steps == 0


def test_epsilon_schedule():
    agent = NECAgent((3,), 2, small(epsilon_start=1.0, epsilon_end=0.1, epsilon_decay_start=10,
                                    epsilon_decay_steps=20), seed=0)
    eps = []
    for steps in (0, 10, 20, 30, 100):
        agent.training_steps = steps
        eps.append(agent._epsilon())
    assert eps == pytest.approx([1.0, 1.0, 0.55, 0.1, 0.1])


def test_save_and_load_keep_everything(tmp_path):
    env = ChainEnv()
    agent = NECAgent(env.observation_shape, env.num_actions, small(), seed=0)
    for _ in range(20):
        run_episode(env, agent)
    agent.save(tmp_path / 'nec.pkl')
    loaded = Agent.load(tmp_path / 'nec.pkl')
    x = env.reset()[0][None, None]
    assert np.allclose(agent.embed(x), loaded.embed(x))
    k = agent.embed(x)[0]
    assert np.allclose(agent.q_values(k), loaded.q_values(k))
    assert loaded.updates == agent.updates and len(loaded.replay) == len(agent.replay)
    assert loaded.stats()['memory'] == agent.stats()['memory']
    run_episode(env, loaded)                                             # and it keeps learning
    assert loaded.updates > agent.updates


def test_death_penalty_lowers_the_targets_before_a_lost_life():
    agent = NECAgent((3,), 2, small(n_step=1, discount=1.0), seed=0)
    agent.set_reward_shaping(type('R', (), {'death_penalty': 4.0, 'death_penalty_decay': 0.5})())
    obs = [np.eye(3, dtype=np.uint8)[i % 3] * 255 for i in range(3)]
    for i in range(3):
        agent.act(obs[i])
        agent.observe(obs[i], 0, 0.0, obs[(i + 1) % 3], False, False, True, {'life_lost': i == 2})
    keys = list(agent._keys)
    agent.end_episode()
    values = [agent.dnds[0].values[agent.dnds[0].find(k)] for k in keys]
    assert values == pytest.approx([-1.0, -2.0, -4.0])


def test_atari_network_and_continuing_a_run(tmp_path):
    from envs import AtariConfig
    from trainer import runs
    from trainer.config import TrainerConfig
    from trainer.session import Experiment, build_trainer
    cfg = NECConfig(key_size=32, knn=10, dnd_size=5000, replay_size=2000, learn_start=100, device='cpu', cpu_threads=2)
    tc = TrainerConfig(epochs=1, steps_per_epoch=300, output_dir=str(tmp_path))
    t = build_trainer(Experiment('MsPacman', 'nec', cfg, AtariConfig(), tc))   # a lost life ends an episode
    assert t.run() == 'finished'
    t.logger.close()
    t.env.close()
    st = t.agent.stats()
    assert st['updates'] > 0 and st['memory'] > 0 and st['device'] == 'cpu'
    assert t.agent.net[0][0].in_channels == 4                            # 4 stacked 84x84 frames, DQN convolutions
    run = runs.read_run(t.logger.run_dir)
    exp = run.experiment()
    assert exp.algorithm == 'nec' and exp.algo_config == cfg
    exp.trainer_config.epochs = 2
    assert runs.continue_conflicts(run, exp) == []
    t2 = build_trainer(exp)
    assert t2.start_epoch == 2 and t2.agent.updates == st['updates']
    t2.run()
    t2.logger.close()
    t2.env.close()
    assert t2.agent.updates > st['updates']


def test_rmsprop_matches_the_update_of_torch_rmsprop():
    import torch
    from rl.nec.network import RMSProp
    w = torch.nn.Parameter(torch.tensor([1.0, -2.0, 0.5]))
    opt = RMSProp([w], lr=0.01, decay=0.9, eps=1e-3)
    ref, s = np.array([1.0, -2.0, 0.5]), np.zeros(3)
    for g in ([0.5, 0.1, -1.0], [0.2, -0.3, 0.0], [1.0, 1.0, 1.0]):
        w.grad = torch.tensor(g)
        opt.step()
        g = np.array(g)
        s = 0.9 * s + 0.1 * g * g                        # torch.optim.RMSprop, no momentum, not centered
        ref = ref - 0.01 * g / (np.sqrt(s) + 1e-3)
    assert np.allclose(w.detach().numpy(), ref, atol=1e-6) and opt.steps == 3
    opt.zero_grad()
    assert w.grad is None


def test_rmsprop_reads_the_state_of_older_checkpoints():
    import torch
    from rl.nec.network import RMSProp
    a, b = torch.nn.Parameter(torch.zeros(2, 3)), torch.nn.Parameter(torch.zeros(4))
    opt = RMSProp([a, b], lr=0.01, decay=0.9, eps=1e-3)
    old = {'state': {0: {'step': torch.tensor(7.0), 'square_avg': torch.full((2, 3), 0.5)},
                     1: {'step': torch.tensor(7.0), 'square_avg': torch.full((4,), 0.25)}},
           'param_groups': [{'lr': 0.01, 'alpha': 0.9, 'eps': 1e-3, 'params': [0, 1]}]}   # torch.optim.RMSprop
    opt.load_state_dict(old)
    assert opt.steps == 7 and float(opt.square_avg[0][1, 2]) == 0.5 and float(opt.square_avg[1][0]) == 0.25
    with pytest.raises(ValueError):
        opt.load_state_dict({'square_avg': [torch.zeros(3)], 'steps': 1})        # not this network


def test_training_on_the_cpu_leaves_the_gpu_alone():
    # torch.optim opened a CUDA context on every step even on the CPU, and stopped with
    # "out of memory" while another program filled the GPU
    import torch
    gpu_was_used = torch.cuda.is_initialized()           # (another test may have used the GPU on purpose)
    env = ChainEnv()
    agent = NECAgent(env.observation_shape, env.num_actions, small(), seed=0)
    for _ in range(10):
        run_episode(env, agent)
    assert agent.updates > 0 and agent.stats()['device'] == 'cpu'
    if not gpu_was_used:
        assert not torch.cuda.is_initialized()
