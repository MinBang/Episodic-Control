"""VAE state embedding for MFEC: training, the file, the keys, and how a run finds it."""
import dataclasses
import pickle

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from envs import AtariConfig                                    # noqa: E402
from rl.episodic import MFECAgent, MFECConfig                   # noqa: E402
from rl.episodic.vae import (Adam, VAEEmbedding, read_vae_file, save_vae_file,  # noqa: E402
                             train_vae)
from trainer import vae as vae_cli                              # noqa: E402
from trainer.config import TrainerConfig                        # noqa: E402
from trainer.session import Experiment, build_trainer           # noqa: E402

SHAPE = (84, 84)


def toy_frames(n, seed=0):
    """Dark screens with one bright block at a random place (a sprite on a background)."""
    rng = np.random.RandomState(seed)
    frames = np.full((n,) + SHAPE, 20, dtype=np.uint8)
    for f in frames:
        r, c = rng.randint(0, 72, size=2)
        f[r:r + 12, c:c + 12] = 230
    return frames


def trained_file(tmp_path, latent=8, epochs=2, game='MsPacman', env=None):
    model, history = train_vae(toy_frames(96), latent_dim=latent, epochs=epochs, batch_size=32, seed=1)
    env = env or {k: getattr(AtariConfig(), k) for k in vae_cli.PREPROCESSING}
    path = tmp_path / ('%s.npz' % game)
    save_vae_file(path, model, dict(game=game, observation_shape=list(SHAPE), latent_dim=latent, env=env,
                                    history=history))
    return path, history


def test_adam_matches_the_adam_update():
    """Reference: Kingma & Ba (2015) as torch.optim.Adam writes it (torch.optim itself is not
    used here: it may open a CUDA context, see Adam's docstring)."""
    rng = np.random.RandomState(0)
    w0 = rng.randn(4).astype(np.float32)
    grads = [rng.randn(4).astype(np.float32) for _ in range(5)]
    p = torch.nn.Parameter(torch.from_numpy(w0.copy()))
    ours = Adam([p], lr=0.01)
    w, m, v = w0.astype(np.float64), np.zeros(4), np.zeros(4)
    for t, g in enumerate(grads, start=1):
        p.grad = torch.from_numpy(g.copy())
        ours.step()
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w = w - 0.01 / (1 - 0.9 ** t) * m / (np.sqrt(v) / np.sqrt(1 - 0.999 ** t) + 1e-8)
    assert np.allclose(p.detach().numpy(), w, atol=1e-6)
    ours.zero_grad()
    assert p.grad is None


def test_training_lowers_the_loss_and_leaves_the_gpu_alone(tmp_path):
    cuda_before = torch.cuda.is_initialized()
    model, history = train_vae(toy_frames(200), latent_dim=8, epochs=4, batch_size=32, seed=0)
    assert len(history) == 4
    assert history[-1]['valid_loss'] < history[0]['valid_loss']
    assert history[-1]['train_loss'] < history[0]['train_loss']
    if not cuda_before:
        assert not torch.cuda.is_initialized()


def test_file_and_keys(tmp_path):
    path, _ = trained_file(tmp_path)
    weights, meta = read_vae_file(path)
    assert meta['latent_dim'] == 8 and meta['game'] == 'MsPacman'
    assert any(k.startswith('deconv') for k in weights)            # the whole VAE is in the file
    emb = VAEEmbedding.load(path)
    assert not any(k.startswith('deconv') for k in emb.weights)    # the embedding keeps the encoder only
    frames = toy_frames(3, seed=5)
    key = emb(frames[0])
    assert key.dtype == np.float32 and key.shape == (8,)
    assert np.array_equal(key, emb(frames[0].copy()))              # same screen, bit-identical key
    assert not np.array_equal(key, emb(frames[1]))
    again = pickle.loads(pickle.dumps(emb))
    assert np.array_equal(again(frames[0]), key)


def test_mfec_agent_with_the_vae_embedding(tmp_path):
    path, _ = trained_file(tmp_path, latent=8)
    config = MFECConfig(projection='VAE', vae_file=str(path), state_dim=64, knn=2, buffer_size=100,
                        knn_index='exact', epsilon_start=0.0, epsilon_end=0.0)
    agent = MFECAgent(SHAPE, 3, config, seed=0)
    assert agent.embedding.output_dim == 8                       # the VAE's latent size, not state_dim
    frames = toy_frames(6, seed=2)
    for i in range(5):
        a = agent.act(frames[i])
        agent.observe(frames[i], a, 1.0, frames[i + 1], False, False, info={'life_lost': False})
    agent.end_episode()
    assert agent.stats()['memory'] > 0
    copy = pickle.loads(pickle.dumps(agent))
    assert np.array_equal(copy.embedding(frames[0]), agent.embedding(frames[0]))
    assert np.array_equal(copy.qec_table.estimate_all(copy.embedding(frames[0])),
                          agent.qec_table.estimate_all(agent.embedding(frames[0])))
    with pytest.raises(ValueError):
        MFECAgent((90, 90), 3, config, seed=0)                    # other screens than the VAE's
    with pytest.raises(ValueError):
        MFECAgent(SHAPE, 3, dataclasses.replace(config, vae_file=''), seed=0)


def test_a_run_finds_and_checks_the_vae(tmp_path):
    def experiment(**algo):
        return Experiment('MsPacman', 'mfec', MFECConfig(projection='VAE', buffer_size=100, knn_index='exact', **algo),
                          AtariConfig(), TrainerConfig(epochs=1, steps_per_epoch=10))

    with pytest.raises(ValueError, match='run.sh vae --game MsPacman'):
        build_trainer(experiment())                               # nothing trained yet

    default = vae_cli.default_vae_path('MsPacman')
    default.parent.mkdir(parents=True)
    other = {k: getattr(AtariConfig(), k) for k in vae_cli.PREPROCESSING}
    other['crop_top'] = 5
    path, _ = trained_file(default.parent, env=other)
    assert path == default
    with pytest.raises(ValueError, match='other screens'):
        build_trainer(experiment())                               # trained with another crop

    trained_file(default.parent)                                  # again, with the run's screens
    exp = experiment()
    trainer = build_trainer(exp)
    try:
        assert exp.algo_config.vae_file == str(default)           # config.json names the file
        assert trainer.agent.embedding.output_dim == 8
        trainer.run()
    finally:
        trainer.logger.close()
        trainer.env.close()

    pac = tmp_path / 'Pong.npz'
    trained_file(tmp_path, game='Pong')
    with pytest.raises(ValueError, match='trained on Pong'):
        build_trainer(experiment(vae_file=str(pac)))


def test_vae_command_trains_on_random_play(tmp_path):
    assert vae_cli.main(['--game', 'MsPacman', '--frames', '80', '--epochs', '1', '--batch', '16',
                         '--latent', '4', '--threads', '1']) == 0
    weights, meta = read_vae_file(vae_cli.default_vae_path('MsPacman'))
    assert meta['game'] == 'MsPacman' and meta['frames'] == 80 and meta['latent_dim'] == 4
    assert meta['observation_shape'] == list(SHAPE)
    assert meta['env'] == {k: getattr(AtariConfig(), k) for k in vae_cli.PREPROCESSING}
    assert len(meta['history']) == 1
