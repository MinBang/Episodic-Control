"""Replay buffer of (state, action, N-step target) (paper Section 3.4).

A state is a stack of the last ``history`` frames. Each frame is stored once
(10^5 frames of 84x84 = 0.7 GB instead of 2.8 GB for stacks); a stack is put
together when it is sampled. Episodes are added whole, in order, so the
earlier frames of an entry are the entries just before it; at the start of an
episode the first frame is repeated.
"""
import numpy as np


class FrameReplay(object):
    def __init__(self, capacity, frame_shape, history):
        self.capacity = int(capacity)
        self.frame_shape = tuple(frame_shape)
        self.history = int(history)
        self.frames = np.zeros((self.capacity,) + self.frame_shape, dtype=np.uint8)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.targets = np.zeros(self.capacity, dtype=np.float32)
        self.back = np.zeros(self.capacity, dtype=np.int16)   # earlier frames of the same episode (<= history-1)
        self.pos = 0       # next row to write (= oldest row when full)
        self.size = 0

    def __len__(self):
        return self.size

    def add_episode(self, frames, actions, targets):
        n = len(frames)
        for t in range(n):
            p = self.pos
            self.frames[p] = frames[t]
            self.actions[p] = actions[t]
            self.targets[p] = targets[t]
            self.back[p] = min(t, self.history - 1)
            self.pos = (p + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def stacks(self, rows):
        """(len(rows), history, *frame_shape) uint8: frame t-history+1 .. t of each row."""
        rows = np.asarray(rows, np.int64)
        offsets = np.arange(self.history - 1, -1, -1)                    # history-1 ... 0
        back = np.minimum(offsets[None, :], self.back[rows][:, None])  # repeat the first frame of the episode
        src = (rows[:, None] - back) % self.capacity
        return self.frames[src]

    def sample(self, batch_size, rng):
        """Random rows whose earlier frames are still stored. When full, the
        oldest history-1 rows are left out: their earlier frames were overwritten."""
        if self.size < self.capacity:
            rows = rng.randint(0, self.size, size=batch_size)
        else:
            rows = (self.pos + rng.randint(self.history - 1, self.capacity, size=batch_size)) % self.capacity
        return self.stacks(rows), self.actions[rows], self.targets[rows]

    def __getstate__(self):
        n = self.size   # rows 0..size-1 are used until the buffer is full
        return {'capacity': self.capacity, 'frame_shape': self.frame_shape, 'history': self.history,
                'pos': self.pos, 'size': n, 'frames': self.frames[:n].copy(), 'actions': self.actions[:n].copy(),
                'targets': self.targets[:n].copy(), 'back': self.back[:n].copy()}

    def __setstate__(self, d):
        self.__init__(d['capacity'], d['frame_shape'], d['history'])
        n = d['size']
        self.frames[:n] = d['frames']
        self.actions[:n] = d['actions']
        self.targets[:n] = d['targets']
        self.back[:n] = d['back']
        self.pos, self.size = d['pos'], n
