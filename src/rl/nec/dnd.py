"""Differentiable neural dictionary (Pritzel et al. 2017, Section 3.1): one per action.

Keys and values live in numpy arrays; a lookup returns the p nearest keys so
that the agent can compute the kernel-weighted value with PyTorch (and get
gradients for those keys and values). Writes are append-only: a key that is
already stored only gets its value updated, Q <- Q + alpha (R - Q) (Eq. 4).
When the dictionary is full, the entry that was least recently a neighbour
of a lookup is overwritten (Section 3.3).

Nearest neighbours come from the kNN indexes of the MFEC table (exact numpy
search or an HNSW graph). Gradient steps move keys only by tiny amounts; the
HNSW graph keeps their position from the last write (re-inserting thousands of
keys per training step would cost far more than it changes), while weights are
always computed from the current keys.
"""
import numpy as np

from ..episodic.qec_table import make_index


def kernel_weights(query, keys, delta):
    """Normalised kernel weights w_i = k(h, h_i) / sum_j k(h, h_j) with
    k(h, h_i) = 1 / (|h - h_i|^2 + delta) (paper Eq. 2 and 5). numpy version
    for acting; the agent uses the same formula in PyTorch for training."""
    d2 = ((keys - query[..., None, :]) ** 2).sum(-1)
    k = 1.0 / (d2 + delta)
    return k / k.sum(-1, keepdims=True)


class DND(object):
    def __init__(self, capacity, key_size, index='approx', ef=100):
        self.capacity = int(capacity)
        self.dimension = int(key_size)
        # np.zeros pages are only allocated once written, so a large capacity
        # costs memory only as the dictionary fills
        self.states = np.zeros((self.capacity, self.dimension), dtype=np.float32)   # keys (name used by the indexes)
        self.values = np.zeros(self.capacity, dtype=np.float32)
        self.lru = np.zeros(self.capacity)
        self.curr_capacity = 0
        self.tm = 0.0
        self.index_kind, self.ef = index, ef
        self._slots = {}                       # hash(key bytes) -> row, exact matches
        self._index = make_index(index, self, ef)
        # RMSProp state of the keys and values (gradient steps, Section 3.4)
        self._sq_keys = np.zeros((self.capacity, self.dimension), dtype=np.float32)
        self._sq_values = np.zeros(self.capacity, dtype=np.float32)

    @property
    def keys(self):
        return self.states

    def __len__(self):
        return self.curr_capacity

    # ------------------------------------------------------------------ lookup
    def touch(self, rows):
        """Rows were neighbours of a lookup: most recently used now."""
        self.lru[rows] = self.tm
        self.tm += 1.0

    def neighbours(self, queries, p):
        """Rows of the min(p, len) nearest keys of every query: (n_queries, k) int64."""
        queries = np.ascontiguousarray(queries, dtype=np.float32).reshape(-1, self.dimension)
        if self.curr_capacity == 0:
            return np.zeros((len(queries), 0), np.int64)
        rows = self._index.search_batch(queries, p)
        self.touch(rows.ravel())
        return rows

    def lookup(self, queries, p, delta):
        """Q estimates sum_i w_i v_i for every query (paper Eq. 1); 0 while empty."""
        queries = np.ascontiguousarray(queries, dtype=np.float32).reshape(-1, self.dimension)
        rows = self.neighbours(queries, p)
        if rows.shape[1] == 0:
            return np.zeros(len(queries))
        w = kernel_weights(queries.astype(np.float64), self.states[rows].astype(np.float64), delta)
        return (w * self.values[rows]).sum(-1)

    def find(self, key, h=None):
        row = self._slots.get(hash(key.tobytes()) if h is None else h)
        if row is not None and np.array_equal(self.states[row], key):
            return row
        return None

    # ------------------------------------------------------------------- write
    def write(self, keys, values, alpha):
        """Write (key, N-step value) pairs in order. A stored key (or one written
        earlier in this batch) gets Q <- Q + alpha (R - Q); new keys are appended,
        overwriting the least recently used rows when full.

        Returns counts: ``inputs``, ``matched`` (key already stored),
        ``repeats_in_batch`` (same key twice in this batch), ``added``, ``replaced``."""
        keys = np.ascontiguousarray(keys, dtype=np.float32).reshape(-1, self.dimension)
        values = np.asarray(values, dtype=np.float64).ravel()
        counts = {'inputs': len(keys), 'matched': 0, 'repeats_in_batch': 0, 'added': 0, 'replaced': 0}
        if len(keys) == 0:
            return counts
        hashes = [hash(k.tobytes()) for k in keys]
        target = np.empty(len(keys), np.int64)    # row, or -1 - i for the i-th new key of this batch
        first_new = {}
        new_items = []
        for i, (k, h) in enumerate(zip(keys, hashes)):
            row = self.find(k, h)
            if row is not None:
                target[i] = row
                counts['matched'] += 1
                continue
            j = first_new.get(h)
            if j is not None and np.array_equal(keys[new_items[j]], k):
                target[i] = -1 - j
                counts['repeats_in_batch'] += 1
                continue
            first_new[h] = len(new_items)
            target[i] = -1 - len(new_items)
            new_items.append(i)
        matched_rows = target[target >= 0]
        if len(matched_rows):
            self.touch(matched_rows)          # written now: not evicted below

        # rows for the new keys: free rows first, then the least recently used ones
        n_new = len(new_items)
        rows = np.empty(n_new, np.int64)
        n_free = min(self.capacity - self.curr_capacity, n_new)
        rows[:n_free] = np.arange(self.curr_capacity, self.curr_capacity + n_free)
        self.curr_capacity += n_free
        if n_free:
            self.touch(rows[:n_free])         # taken now: not chosen as victims below
        n_evict = n_new - n_free
        if n_evict > 0:
            if n_evict >= self.curr_capacity:      # more new keys than the dictionary holds
                victims = np.argsort(self.lru[:self.curr_capacity], kind='stable')
                victims = np.resize(victims, n_evict)
            else:
                victims = np.argpartition(self.lru[:self.curr_capacity], n_evict - 1)[:n_evict]
            rows[n_free:] = victims
            for r in set(int(v) for v in victims):
                h = hash(self.states[r].tobytes())
                if self._slots.get(h) == r:
                    del self._slots[h]
            counts['replaced'] = n_evict
        counts['added'] = n_new

        # apply in order: appended value, then tabular updates (Eq. 4)
        written = {}
        for i in range(len(keys)):
            t = target[i]
            if t < 0:
                j = -1 - t
                row = int(rows[j])
                if new_items[j] == i:          # first occurrence: append
                    self.states[row] = keys[i]
                    self.values[row] = values[i]
                    self._sq_keys[row] = 0.0
                    self._sq_values[row] = 0.0
                    self._slots[hashes[i]] = row
                    written[row] = i
                    continue
                t = row
            self.values[t] += alpha * (values[i] - self.values[t])
        if written:
            w_rows = np.fromiter(written.keys(), np.int64)
            self.touch(w_rows)
            self._index.set(w_rows, self.states[w_rows])
        return counts

    # --------------------------------------------------------------- gradients
    def apply_gradients(self, rows, grad_keys, grad_values, lr, decay, eps):
        """One RMSProp step on the keys and values that were neighbours in a
        training batch (rows may repeat: their gradients are summed)."""
        rows = np.asarray(rows, np.int64).ravel()
        if rows.size == 0 or lr == 0:
            return
        grad_keys = np.asarray(grad_keys, np.float32).reshape(-1, self.dimension)
        grad_values = np.asarray(grad_values, np.float32).ravel()
        uniq, inverse = np.unique(rows, return_inverse=True)
        gk = np.zeros((len(uniq), self.dimension), np.float32)
        gv = np.zeros(len(uniq), np.float32)
        np.add.at(gk, inverse, grad_keys)
        np.add.at(gv, inverse, grad_values)
        for r in uniq:   # the stored hash follows the key
            h = hash(self.states[r].tobytes())
            if self._slots.get(h) == r:
                del self._slots[h]
        self._sq_keys[uniq] = decay * self._sq_keys[uniq] + (1 - decay) * gk * gk
        self._sq_values[uniq] = decay * self._sq_values[uniq] + (1 - decay) * gv * gv
        self.states[uniq] -= lr * gk / (np.sqrt(self._sq_keys[uniq]) + eps)
        self.values[uniq] -= lr * gv / (np.sqrt(self._sq_values[uniq]) + eps)
        for r in uniq:
            self._slots[hash(self.states[r].tobytes())] = int(r)
        if self._index.kind == 'exact':   # cheap: keep the norms exact (the HNSW graph is not re-linked)
            self._index.set(uniq, self.states[uniq])

    # ---------------------------------------------------------------- pickling
    def __getstate__(self):
        n = self.curr_capacity
        return {'capacity': self.capacity, 'dimension': self.dimension, 'curr_capacity': n, 'tm': self.tm,
                'index': self.index_kind, 'ef': self.ef,
                'keys': self.states[:n].copy(), 'values': self.values[:n].copy(), 'lru': self.lru[:n].copy(),
                'sq_keys': self._sq_keys[:n].copy(), 'sq_values': self._sq_values[:n].copy()}

    def __setstate__(self, d):
        self.__init__(d['capacity'], d['dimension'], d['index'], d['ef'])
        n = d['curr_capacity']
        self.states[:n] = d['keys']
        self.values[:n] = d['values']
        self.lru[:n] = d['lru']
        self._sq_keys[:n] = d['sq_keys']
        self._sq_values[:n] = d['sq_values']
        self.curr_capacity = n
        self.tm = d['tm']
        for i in range(n):
            self._slots[hash(self.states[i].tobytes())] = i
        self._index.rebuild()
