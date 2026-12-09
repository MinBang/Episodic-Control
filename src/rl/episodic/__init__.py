"""Model-Free Episodic Control (Blundell et al., 2016, arXiv:1606.04460)."""
from .config import MFECConfig
from .embedding import RandomProjection
from .qec_table import LRU_KNN, QECTable
from .agent import MFECAgent

__all__ = ['MFECConfig', 'RandomProjection', 'LRU_KNN', 'QECTable', 'MFECAgent']
