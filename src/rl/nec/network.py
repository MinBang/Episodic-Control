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


class RMSProp(object):
    """RMSProp for the network: the update of ``torch.optim.RMSprop`` with its
    defaults (no momentum, not centered)::

        s = decay * s + (1 - decay) * g²        w -= lr * g / (sqrt(s) + eps)

    Written out because torch's optimizers check for GPU graph capture on every
    step, which opens a CUDA context even when the network is on the CPU; with
    the GPU full (another program), that fails and training stops."""

    def __init__(self, params, lr, decay, eps):
        torch = import_torch()
        self.params = list(params)
        self.lr, self.decay, self.eps = lr, decay, eps
        self.square_avg = [torch.zeros_like(p) for p in self.params]
        self.steps = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        torch = import_torch()
        with torch.no_grad():
            for p, s in zip(self.params, self.square_avg):
                if p.grad is None:
                    continue
                g = p.grad
                s.mul_(self.decay).addcmul_(g, g, value=1.0 - self.decay)
                p.addcdiv_(g, s.sqrt().add_(self.eps), value=-self.lr)
        self.steps += 1

    def state_dict(self):
        return {'square_avg': [s.detach().clone() for s in self.square_avg], 'steps': self.steps}

    def load_state_dict(self, state):
        """Also reads the state of ``torch.optim.RMSprop`` (checkpoints of older versions)."""
        if 'state' in state:   # torch: {'state': {parameter index: {'step', 'square_avg'}}, 'param_groups': ...}
            per_param = state['state']
            squares = [per_param.get(i, {}).get('square_avg') for i in range(len(self.params))]
            steps = [int(float(v['step'])) for v in per_param.values() if 'step' in v]
            self.steps = max(steps) if steps else 0
        else:
            squares, self.steps = state['square_avg'], int(state.get('steps', 0))
        if len(squares) != len(self.params):
            raise ValueError('optimizer state for %d parameters, the network has %d' % (len(squares), len(self.params)))
        for i, (p, s) in enumerate(zip(self.params, squares)):
            if s is not None:
                if tuple(s.shape) != tuple(p.shape):
                    raise ValueError('optimizer state of shape %s for a parameter of shape %s'
                                     % (tuple(s.shape), tuple(p.shape)))
                self.square_avg[i] = s.detach().to(device=p.device, dtype=p.dtype).clone()
