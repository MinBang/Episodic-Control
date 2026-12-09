"""Embedding network (PyTorch). Images get the convolutional network of DQN
(Mnih et al. 2015), as in the paper, with its last layer producing the key;
other observations (e.g. the small test environments) get a small MLP."""
import logging
import subprocess

log = logging.getLogger(__name__)

GPU_MIN_FREE_MIB = 2048   # 'auto' uses the GPU only with this much free memory


def import_torch():
    try:
        import torch
    except ImportError:
        raise ImportError('NEC needs PyTorch: run ./install.sh again, or '
                          '.venv/bin/python -m pip install torch') from None
    return torch


def build_embedding(observation_shape, history, key_size):
    torch = import_torch()
    nn = torch.nn
    shape = tuple(observation_shape)
    if len(shape) == 2 and min(shape) >= 36:      # an image (84x84): the DQN convolutions
        conv = nn.Sequential(
            nn.Conv2d(history, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten())
        with torch.no_grad():
            n = conv(torch.zeros((1, history) + shape)).shape[1]
        return nn.Sequential(conv, nn.Linear(n, 512), nn.ReLU(), nn.Linear(512, key_size))
    n = history
    for s in shape:
        n *= s
    return nn.Sequential(nn.Flatten(), nn.Linear(n, 256), nn.ReLU(), nn.Linear(256, key_size))


def _gpu_free_mib():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits', '-i', '0'],
                             capture_output=True, text=True, timeout=10)
        return int(out.stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def resolve_device(name):
    """'cpu', 'cuda', or 'auto' (the GPU if it has GPU_MIN_FREE_MIB free)."""
    torch = import_torch()
    if name == 'cpu':
        return torch.device('cpu')
    if name == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('device=cuda, but PyTorch finds no usable GPU')
        return torch.device('cuda')
    if torch.cuda.is_available():
        free = _gpu_free_mib()
        if free is None or free >= GPU_MIN_FREE_MIB:
            return torch.device('cuda')
        log.info('the GPU has only %d MiB free (needs %d): NEC runs on the CPU', free, GPU_MIN_FREE_MIB)
    return torch.device('cpu')
