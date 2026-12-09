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


def make_embedding(kind, input_dim, output_dim, rng):
    if kind == 'random':
        return RandomProjection(input_dim, output_dim, rng)
    if kind == 'VAE':
        raise NotImplementedError('VAE embedding is not implemented; use projection=random')
    raise ValueError('unknown projection %r' % kind)
