import numpy as np


class RandomProjection(object):
    """phi(x) = A x with A in R^{F x D}, entries ~ N(0, 1) (paper, Section 3)."""

    def __init__(self, input_dim, output_dim, rng):
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.matrix = rng.randn(self.output_dim, self.input_dim).astype(np.float32)

    def __call__(self, observation):
        """Project one observation.

        Always project one observation at a time: an estimate and the stored
        value of the same observation must give bit-identical vectors, and a
        batched matrix product may round differently.
        """
        return np.dot(self.matrix, np.asarray(observation).ravel())


def make_embedding(kind, input_dim, output_dim, rng, vae_file='', observation_shape=None):
    """``random``: RandomProjection to ``output_dim``. ``VAE``: the encoder in
    ``vae_file`` (its latent size is the key size, ``output_dim`` is not used)."""
    if kind == 'random':
        return RandomProjection(input_dim, output_dim, rng)
    if kind == 'VAE':
        from .vae import VAEEmbedding
        if not vae_file:
            raise ValueError('projection=VAE needs a VAE file (train one with ./run.sh vae --game <game>)')
        embedding = VAEEmbedding.load(vae_file)
        if observation_shape is not None and tuple(observation_shape) != embedding.observation_shape:
            raise ValueError('the VAE %s was trained on %s observations, not %s'
                             % (vae_file, embedding.observation_shape, tuple(observation_shape)))
        return embedding
    raise ValueError('unknown projection %r' % kind)
