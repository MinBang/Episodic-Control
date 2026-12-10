"""VAE state embedding: MFEC with a learned representation instead of random projections.

A random projection only makes the pixel distance cheaper: two screens are close
when their pixels are close. The MFEC paper (Blundell et al. 2016) also used the
latent space of a variational autoencoder (VAE) trained on frames of the game.
Here a convolutional VAE (the DQN convolutions as encoder, mirrored as decoder)
is trained once per game on frames of random play (``./run.sh vae --game
MsPacman``, see trainer/vae.py); MFEC then uses the mean mu(x) of the latent
distribution as the key of a state.

The encoder is fixed after training, so the same screen always gives the same
key: exact matches and the max update work as with random projections. The
encoder weights are kept in the agent (and its checkpoint), so a run no longer
needs the file once it has started. PyTorch is imported only when a VAE is
trained or used, and runs on the CPU (one observation per step is fast there,
and the GPU stays free for other work).
"""
import json
import os
import tempfile

import numpy as np

FORMAT = 1
ENCODER_PARTS = ('encoder', 'mu')


def import_torch():
    try:
        import torch
    except ImportError:
        raise ImportError('the VAE embedding needs PyTorch: run ./install.sh again, or '
                          '.venv/bin/python -m pip install torch') from None
    return torch


def _sizes(observation_shape):
    """Spatial sizes after each of the three DQN convolutions."""
    h, w = observation_shape
    s1 = ((h - 8) // 4 + 1, (w - 8) // 4 + 1)
    s2 = ((s1[0] - 4) // 2 + 1, (s1[1] - 4) // 2 + 1)
    s3 = (s2[0] - 2, s2[1] - 2)
    return s1, s2, s3


def build_vae(observation_shape, latent_dim):
    """Convolutional VAE for one grayscale frame; ``decode`` returns logits."""
    torch = import_torch()
    nn = torch.nn
    shape = tuple(int(s) for s in observation_shape)
    if len(shape) != 2 or min(shape) < 36:
        raise ValueError('the VAE needs a 2-D image of at least 36x36, not %s' % (shape,))
    s1, s2, s3 = _sizes(shape)
    flat = 64 * s3[0] * s3[1]

    class ConvVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=8, stride=4), nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
                nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
                nn.Flatten(), nn.Linear(flat, 512), nn.ReLU())
            self.mu = nn.Linear(512, latent_dim)
            self.logvar = nn.Linear(512, latent_dim)
            self.decoder_fc = nn.Sequential(nn.Linear(latent_dim, 512), nn.ReLU(), nn.Linear(512, flat), nn.ReLU())
            self.deconv1 = nn.ConvTranspose2d(64, 64, kernel_size=3, stride=1)
            self.deconv2 = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2)
            self.deconv3 = nn.ConvTranspose2d(32, 1, kernel_size=8, stride=4)

        def encode(self, x):
            h = self.encoder(x)
            return self.mu(h), self.logvar(h)

        def decode(self, z):
            y = self.decoder_fc(z).view(-1, 64, s3[0], s3[1])
            y = torch.relu(self.deconv1(y, output_size=s2))
            y = torch.relu(self.deconv2(y, output_size=s1))
            return self.deconv3(y, output_size=shape)

    return ConvVAE()


def frames_to_tensor(torch, frames):
    """uint8 (N, H, W) -> float (N, 1, H, W) in [0, 1]."""
    x = np.asarray(frames, dtype=np.float32) * np.float32(1.0 / 255.0)
    return torch.from_numpy(x.reshape((x.shape[0], 1) + x.shape[1:]))


def vae_loss(torch, model, x, beta, sample=True):
    """(loss, reconstruction, KL) per frame: Bernoulli reconstruction + beta * KL(q(z|x) || N(0, I))."""
    mu, logvar = model.encode(x)
    z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if sample else mu
    logits = model.decode(z)
    n = x.shape[0]
    rec = torch.nn.functional.binary_cross_entropy_with_logits(logits, x, reduction='sum') / n
    kl = -0.5 * torch.sum(1.0 + logvar - mu * mu - torch.exp(logvar)) / n
    return rec + beta * kl, rec, kl


class Adam(object):
    """Adam (Kingma & Ba 2015) with the update of torch.optim.Adam (no weight
    decay, no amsgrad). torch.optim is not used because its step checks the CUDA
    graph capture state, which opens a CUDA context even for CPU tensors (and
    fails when another program fills the GPU); see rl/nec/network.RMSProp."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        torch = import_torch()
        self.params = list(params)
        self.lr, self.betas, self.eps = float(lr), betas, float(eps)
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.steps = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        torch = import_torch()
        self.steps += 1
        b1, b2 = self.betas
        c1, c2 = 1.0 - b1 ** self.steps, 1.0 - b2 ** self.steps
        with torch.no_grad():
            for p, m, v in zip(self.params, self.m, self.v):
                if p.grad is None:
                    continue
                g = p.grad
                m.mul_(b1).add_(g, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                denom = (v.sqrt() / (c2 ** 0.5)).add_(self.eps)
                p.addcdiv_(m, denom, value=-self.lr / c1)


def train_vae(frames, latent_dim=64, epochs=10, batch_size=128, lr=1e-3, beta=1.0, seed=0,
              valid_share=0.05, log=None, should_stop=None):
    """Train a VAE on uint8 frames (N, H, W). Returns (model, history): per epoch
    the mean training loss and the validation loss / reconstruction / KL per frame
    (validation with z = mu, as the embedding uses it)."""
    torch = import_torch()
    frames = np.asarray(frames, dtype=np.uint8)
    if frames.ndim != 3 or len(frames) < 2:
        raise ValueError('frames must be (N, H, W) with N >= 2')
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    model = build_vae(frames.shape[1:], latent_dim)
    optimizer = Adam(model.parameters(), lr)
    order = rng.permutation(len(frames))
    n_valid = int(len(frames) * valid_share) if len(frames) >= 40 else 0
    valid, train = order[:n_valid], order[n_valid:]
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        perm = rng.permutation(train)
        for start in range(0, len(perm), batch_size):
            x = frames_to_tensor(torch, frames[perm[start:start + batch_size]])
            loss, _, _ = vae_loss(torch, model, x, beta)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * x.shape[0]
            count += x.shape[0]
            if should_stop is not None and should_stop():
                break
        entry = {'epoch': epoch, 'train_loss': total / max(count, 1)}
        if n_valid:
            model.eval()
            sums = np.zeros(3)
            with torch.no_grad():
                for start in range(0, n_valid, batch_size):
                    x = frames_to_tensor(torch, frames[valid[start:start + batch_size]])
                    parts = vae_loss(torch, model, x, beta, sample=False)
                    sums += np.array([float(p) for p in parts]) * x.shape[0]
            entry.update(zip(('valid_loss', 'valid_reconstruction', 'valid_kl'), sums / n_valid))
        history.append(entry)
        if log is not None:
            log(entry)
        if should_stop is not None and should_stop():
            break
    model.eval()
    return model, history


# ------------------------------------------------------------------ file
def save_vae_file(path, model, meta):
    """Weights (all of the VAE) and meta data (JSON) in one .npz file."""
    path = str(path)
    if not path.endswith('.npz'):
        raise ValueError('the VAE file must end with .npz')
    arrays = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    meta = dict(meta, format=FORMAT)
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix='.npz', dir=folder)
    os.close(fd)
    try:
        np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def read_vae_file(path, weights=True):
    """(weights, meta) of a VAE file; weights is None with ``weights=False``."""
    with np.load(str(path), allow_pickle=False) as f:
        meta = json.loads(str(f['meta']))
        if meta.get('format') != FORMAT:
            raise ValueError('%s: unknown VAE file format %r' % (path, meta.get('format')))
        arrays = {k: f[k] for k in f.files if k != 'meta'} if weights else None
    return arrays, meta


# ------------------------------------------------------------------ embedding
class VAEEmbedding(object):
    """phi(x) = mu(x), the mean of q(z | x) of a trained VAE encoder."""

    def __init__(self, weights, meta, path=None):
        self.weights = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()
                        if k.split('.')[0] in ENCODER_PARTS}
        self.meta = dict(meta)
        self.path = None if path is None else str(path)
        self.observation_shape = tuple(int(s) for s in meta['observation_shape'])
        self.input_dim = int(np.prod(self.observation_shape))
        self.output_dim = int(meta['latent_dim'])
        self._net = None

    @classmethod
    def load(cls, path):
        weights, meta = read_vae_file(path)
        return cls(weights, meta, path)

    def _network(self):
        if self._net is None:
            torch = import_torch()
            model = build_vae(self.observation_shape, self.output_dim)
            result = model.load_state_dict({k: torch.from_numpy(v) for k, v in self.weights.items()}, strict=False)
            missing = [k for k in result.missing_keys if k.split('.')[0] in ENCODER_PARTS]
            if missing or result.unexpected_keys:
                raise ValueError('VAE weights do not fit: missing %s, unexpected %s'
                                 % (missing, result.unexpected_keys))
            self._net = torch.nn.Sequential(model.encoder, model.mu).eval()
        return self._net

    def __call__(self, observation):
        """Embed one observation (always one at a time: the same screen must give a bit-identical key)."""
        torch = import_torch()
        net = self._network()
        x = frames_to_tensor(torch, np.asarray(observation).reshape((1,) + self.observation_shape))
        with torch.inference_mode():
            return net(x)[0].numpy().copy()

    def __getstate__(self):
        state = dict(self.__dict__)
        state['_net'] = None
        return state
