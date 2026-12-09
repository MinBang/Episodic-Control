"""Reinforcement learning algorithms (environment independent).

Importing ``rl`` registers the built-in algorithms. To add one, create a
sub-package, register its Agent with ``@register_algorithm`` and import it
below (see docs/REQUIREMENTS.md, section 4).
"""
from .base import Agent
from .registry import AlgorithmSpec, get_algorithm, list_algorithms, register_algorithm

from . import episodic  # noqa: F401  (registers 'mfec')
from . import nec  # noqa: F401  (registers 'nec'; PyTorch is imported only when an agent is made)

__all__ = ['Agent', 'AlgorithmSpec', 'get_algorithm', 'list_algorithms', 'register_algorithm']
