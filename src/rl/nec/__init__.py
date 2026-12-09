"""Neural Episodic Control (Pritzel et al., 2017, arXiv:1703.01988).

Needs PyTorch only when an agent is created, so the rest of the program (and
MFEC) works without it."""
from .config import NECConfig
from .dnd import DND
from .replay import FrameReplay
from .agent import NECAgent, n_step_targets

__all__ = ['NECConfig', 'DND', 'FrameReplay', 'NECAgent', 'n_step_targets']
