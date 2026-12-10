"""Neural Episodic Control agent (Pritzel et al. 2017, Algorithm 1).

Every step: the stacked frames go through the CNN to a key h; Q(s, a) is read
from the DND of every action (Eq. 1, p nearest keys, kernel Eq. 5); the action
is epsilon-greedy. At the end of an episode the N-step targets (Eq. 3) are
written to the DNDs (Eq. 4) and to the replay buffer (the paper notes that
batching the writes at the end of an episode is fine and faster). Every
``update_every`` steps a minibatch from the replay buffer trains the CNN and
the neighbouring keys and values by RMSProp on the L2 loss (Section 3.4).
"""
import collections
import logging

import numpy as np

from ..base import Agent
from ..registry import register_algorithm
from .config import NECConfig
from .dnd import DND
from .network import RMSProp, build_embedding, import_torch, resolve_device
from .replay import FrameReplay

log = logging.getLogger(__name__)


def n_step_targets(rewards, q_max, discount, n):
    """Q^(N)(s_t, a_t) for every step t of an episode (paper Eq. 3): the next n
    rewards plus discount^n * max_a Q(s_{t+n}, a) while s_{t+n} is in the episode
    (``q_max[t]`` = max_a Q(s_t, a) estimated when acting at t). The end of the
    episode is terminal, so the last n steps get the plain discounted sum."""
    rewards = np.asarray(rewards, np.float64)
    q_max = np.asarray(q_max, np.float64)
    T = len(rewards)
    g = np.zeros(T + 1)                       # discounted return to the end of the episode
    for t in range(T - 1, -1, -1):
        g[t] = rewards[t] + discount * g[t + 1]
    out = g[:T].copy()
    t = np.arange(T)
    inside = t + n < T
    end = t[inside] + n
    out[inside] += discount ** n * (q_max[end] - g[end])   # sum of n rewards = g_t - γⁿ g_{t+n}
    return out


def death_penalties(deaths, penalty, decay):
    """-P * decay^k for the state k steps before a lost life (summed over deaths)."""
    out = np.zeros(len(deaths))
    p = 0.0
    for i in range(len(deaths) - 1, -1, -1):
        p *= decay
        if deaths[i]:
            p += penalty
        out[i] = p
    return out


def _to_cpu(obj):
    torch = import_torch()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


EPISODE_FIELDS = ('_history', '_frames', '_keys', '_actions', '_rewards', '_deaths', '_qmax',
                  '_last_obs', '_last_key', '_last_q')


@register_algorithm(
    'nec', config_cls=NECConfig, title='NEC (Neural Episodic Control)',
    ko='DQN 의 CNN 이 화면(최근 4 프레임)을 키로 바꾸고, 행동마다 미분 가능한 kNN 메모리(DND)에 (키, N-step Q 값)을 쌓는다. '
       'Q 는 가까운 p개 키의 거리 가중 평균이고, 리플레이 버퍼로 CNN 과 메모리의 키·값을 함께 학습한다. '
       '논문은 보상을 자르지 않으므로 보상 탭에서 raw 를 권장. PyTorch 사용 (GPU 여유가 없으면 CPU).',
    en='The DQN convolutional network turns the screen (last 4 frames) into a key; one differentiable kNN memory '
       '(DND) per action stores (key, N-step Q value). Q is the distance-weighted mean of the p nearest keys; a '
       'replay buffer trains the network and the stored keys and values together. The paper does not clip '
       'rewards (use raw on the reward tab). Uses PyTorch (the CPU when the GPU has no room).',
    reference='Pritzel et al., Neural Episodic Control, ICML 2017, arXiv:1703.01988')
class NECAgent(Agent):

    def __init__(self, observation_shape, num_actions, config=None, seed=None):
        config = config if config is not None else NECConfig()
        super(NECAgent, self).__init__(observation_shape, num_actions, config, seed)
        torch = import_torch()
        self.rng = np.random.RandomState(seed)
        torch.manual_seed(0 if seed is None else int(seed))
        self._setup_torch()
        c = config
        self.dnds = [DND(c.dnd_size, c.key_size, c.knn_index, c.approx_ef) for _ in range(self.num_actions)]
        self.replay = FrameReplay(c.replay_size, self.observation_shape, c.frame_history)
        self.training_steps = 0
        self.updates = 0
        self.last_loss = None
        self.epsilon = self._epsilon()
        self.acting_epsilon = self.epsilon
        self.memory_totals = {'inputs': 0, 'repeats': 0, 'added': 0, 'replaced': 0}
        self.last_update = None
        self.death_penalty, self.death_penalty_decay = 0.0, 0.0
        self._reset_episode()

    def _setup_torch(self, net_state=None, optimizer_state=None):
        torch = import_torch()
        c = self.config
        self.device = resolve_device(c.device)
        if self.device.type == 'cpu':
            torch.set_num_threads(c.cpu_threads)
        self.net = build_embedding(self.observation_shape, c.frame_history, c.key_size).to(self.device)
        if net_state is not None:
            self.net.load_state_dict(net_state)
        # written-out RMSProp: torch.optim would open a CUDA context even on the CPU (see RMSProp)
        self.optimizer = RMSProp(self.net.parameters(), c.learning_rate, c.rmsprop_decay, c.rmsprop_eps)
        if optimizer_state is not None:
            self.optimizer.load_state_dict(optimizer_state)

    def _reset_episode(self):
        self._history = collections.deque(maxlen=self.config.frame_history)
        self._frames, self._keys, self._actions, self._rewards, self._deaths, self._qmax = [], [], [], [], [], []
        self._last_obs = self._last_key = self._last_q = None

    def _epsilon(self):
        """epsilon_start until epsilon_decay_start, then linear to epsilon_end."""
        c = self.config
        steps = self.training_steps - c.epsilon_decay_start
        if c.epsilon_decay_steps <= 0:
            return c.epsilon_start if steps < 0 else c.epsilon_end
        frac = min(1.0, max(0.0, steps / float(c.epsilon_decay_steps)))
        return c.epsilon_start + frac * (c.epsilon_end - c.epsilon_start)

    # ------------------------------------------------------------------ acting
    def embed(self, stacks):
        """Keys of stacked frames (n, history, *shape) uint8 -> (n, key_size) float32."""
        torch = import_torch()
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(stacks)).to(self.device).float().div_(255.0)
            return self.net(x).cpu().numpy()

    def q_values(self, key):
        """Q(s, a) for every action from the DNDs (paper Eq. 1); 0 for an empty DND."""
        c = self.config
        return np.array([dnd.lookup(key[None], c.knn, c.kernel_delta)[0] for dnd in self.dnds])

    def _prepare(self, observation):
        """Stack the frame, compute the key and the Q values (once per observation)."""
        if observation is self._last_obs:
            return
        if not self._history:                 # episode start: repeat the first frame
            self._history.extend([observation] * self.config.frame_history)
        else:
            self._history.append(observation)
        key = self.embed(np.stack(self._history)[None])[0]
        self._last_obs, self._last_key, self._last_q = observation, key, self.q_values(key)

    def act(self, observation, training=True, epsilon=None):
        self._prepare(observation)
        if epsilon is None:
            epsilon = self.epsilon if training else self.config.eval_epsilon
        self.acting_epsilon = epsilon
        if epsilon > 0 and self.rng.rand() < epsilon:
            return int(self.rng.randint(self.num_actions))
        q = self._last_q
        best = np.flatnonzero(q == q.max())    # random tie-break (all 0 while the memory is empty)
        return int(best[self.rng.randint(len(best))])

    # ---------------------------------------------------------------- learning
    def observe(self, observation, action, reward, next_observation,
                terminated, truncated, training=True, info=None):
        if not training:
            return
        self._prepare(observation)
        self._frames.append(np.array(observation, dtype=np.uint8, copy=True))
        self._keys.append(self._last_key)
        self._actions.append(int(action))
        self._rewards.append(float(reward))
        self._deaths.append(bool(info and info.get('life_lost')))
        self._qmax.append(float(self._last_q.max()))
        self.training_steps += 1
        self.epsilon = self._epsilon()
        c = self.config
        if (self.training_steps >= c.learn_start and self.training_steps % c.update_every == 0
                and len(self.replay) >= c.batch_size):
            self.train_step()

    def end_episode(self, training=True):
        """Write the episode: N-step targets to the DNDs and the replay buffer."""
        out = {}
        n = len(self._rewards)
        if training and n:
            c = self.config
            targets = n_step_targets(self._rewards, self._qmax, c.discount, c.n_step)
            if self.death_penalty:
                targets = targets - death_penalties(self._deaths, self.death_penalty, self.death_penalty_decay)
            keys = np.stack(self._keys)
            actions = np.asarray(self._actions)
            total = {'inputs': 0, 'matched': 0, 'repeats_in_batch': 0, 'added': 0, 'replaced': 0}
            for a in np.unique(actions):
                mask = actions == a
                for k, v in self.dnds[a].write(keys[mask], targets[mask], c.alpha).items():
                    total[k] += v
            self.replay.add_episode(self._frames, actions, targets)
            self.last_update = {'inputs': total['inputs'], 'repeats': total['matched'] + total['repeats_in_batch'],
                                'added': total['added'], 'replaced': total['replaced']}
            for k, v in self.last_update.items():
                self.memory_totals[k] += v
            out = dict(self.last_update)
        self._reset_episode()
        return out

    def train_step(self):
        """One RMSProp step on a replay minibatch: L2 loss between the DND
        estimate Q(s, a) and the stored N-step target, through the CNN and the
        p neighbouring keys and values of each sample."""
        torch = import_torch()
        c = self.config
        stacks, actions, targets = self.replay.sample(c.batch_size, self.rng)
        x = torch.from_numpy(stacks).to(self.device).float().div_(255.0)
        h = self.net(x)
        h_np = h.detach().cpu().numpy()
        preds, goals, groups = [], [], []
        for a in np.unique(actions):
            dnd = self.dnds[a]
            idx = np.flatnonzero(actions == a)
            rows = dnd.neighbours(h_np[idx], c.knn)
            if rows.shape[1] == 0:
                continue
            keys = torch.tensor(dnd.states[rows], device=self.device, requires_grad=True)    # (m, p, d)
            values = torch.tensor(dnd.values[rows], device=self.device, requires_grad=True)  # (m, p)
            ha = h[torch.as_tensor(idx, device=self.device)]
            kern = 1.0 / (((ha[:, None, :] - keys) ** 2).sum(-1) + c.kernel_delta)
            preds.append((kern / kern.sum(1, keepdim=True) * values).sum(1))
            goals.append(targets[idx])
            groups.append((dnd, rows, keys, values))
        if not preds:
            return None
        pred = torch.cat(preds)
        goal = torch.as_tensor(np.concatenate(goals), device=self.device, dtype=pred.dtype)
        loss = ((pred - goal) ** 2).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        for dnd, rows, keys, values in groups:
            dnd.apply_gradients(rows, keys.grad.cpu().numpy(), values.grad.cpu().numpy(),
                                c.learning_rate, c.rmsprop_decay, c.rmsprop_eps)
        self.updates += 1
        self.last_loss = float(loss.item())
        return self.last_loss

    def set_reward_shaping(self, reward_config):
        """Death penalty fading backwards from each lost life (as for MFEC): the
        N-step target of the state k steps before a lost life gets -P * decay^k."""
        self.death_penalty = float(getattr(reward_config, 'death_penalty', 0.0))
        self.death_penalty_decay = float(getattr(reward_config, 'death_penalty_decay', 0.0))

    def stats(self):
        """Numbers for the GUI / logs (the same memory keys as MFEC, plus training)."""
        sizes = [len(d) for d in self.dnds]
        t = self.memory_totals
        last = self.last_update or {}
        return {'epsilon': self.epsilon,
                'eval_epsilon': self.config.eval_epsilon,
                'acting_epsilon': self.acting_epsilon,
                'knn_index': self.dnds[0]._index.kind if self.dnds else '-',
                'memory': int(sum(sizes)),
                'memory_capacity': int(self.config.dnd_size * self.num_actions),
                'memory_per_action': sizes,
                'last_added': last.get('added', 0),
                'last_repeats': last.get('repeats', 0),
                'last_replaced': last.get('replaced', 0),
                'repeat_rate': t['repeats'] / float(t['inputs']) if t['inputs'] else 0.0,
                'replaced_total': t['replaced'],
                'updates': self.updates,
                'loss': self.last_loss,
                'replay': len(self.replay),
                'device': self.device.type}

    # ------------------------------------------------------------ persistence
    def __getstate__(self):
        """Tensors are saved on the CPU (a checkpoint from a GPU loads anywhere);
        checkpoints are written between episodes, so the episode trace is not saved."""
        d = self.__dict__.copy()
        d['net'] = _to_cpu(self.net.state_dict())
        d['optimizer'] = _to_cpu(self.optimizer.state_dict())
        d.pop('device', None)
        for k in EPISODE_FIELDS:
            d.pop(k, None)
        return d

    def __setstate__(self, d):
        d = dict(d)
        net_state, optimizer_state = d.pop('net'), d.pop('optimizer')
        self.__dict__.update(d)
        self._setup_torch(net_state, optimizer_state)
        self._reset_episode()
