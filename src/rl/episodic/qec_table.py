"""Q^EC table: one kNN buffer per action (paper, Section 2).

Original author: sudeep raja. Batch updates, exact-match hash table and the
exact / approximate kNN indexes were added later.

Two lookups per buffer:
* exact match ("is this state stored?"): a hash table of the state bytes, so
  it is always exact and costs O(1), whatever kNN index is used;
* k nearest neighbours of an unseen state: ``ExactIndex`` (numpy, compares
  with every stored state; slower as the memory grows) or ``ApproxIndex``
  (HNSW graph from hnswlib; about constant time, finds ~97-99% of the true
  nearest neighbours).
"""
import logging
import os

import numpy as np

log = logging.getLogger(__name__)

INDEX_KINDS = ('approx', 'exact')


def hnswlib_available():
    try:
        import hnswlib  # noqa: F401
        return True
    except ImportError:
        return False


# --------------------------------------------------------------------- indexes
class ExactIndex(object):
    """Exact kNN by comparing with every stored state (numpy, float32 BLAS)."""

    kind = 'exact'

    def __init__(self, buffer):
        self.buf = buffer
        self.norms = np.zeros(buffer.capacity, dtype=np.float32)

    def set(self, slots, vectors):
        self.norms[slots] = np.einsum('ij,ij->i', vectors, vectors)

    def rebuild(self):
        n = self.buf.curr_capacity
        if n:
            self.set(np.arange(n), self.buf.states[:n])

    def search(self, key, k):
        n = self.buf.curr_capacity
        states = self.buf.states[:n]
        if k >= n:
            return np.arange(n)
        # |x - q|^2 = |x|^2 - 2 x.q + |q|^2 in float32, then the best candidates
        # are re-ranked with exact float64 distances (float32 can swap near ties)
        approx = self.norms[:n] - 2.0 * (states @ key)
        m = min(n, k + 16)
        cand = np.argpartition(approx, m - 1)[:m] if m < n else np.arange(n)
        exact = ((states[cand].astype(np.float64) - key.astype(np.float64)) ** 2).sum(1)
        return cand[np.argpartition(exact, k - 1)[:k]]

    def search_batch(self, keys, k):
        """k nearest stored rows of every key: (len(keys), min(k, stored)) int64."""
        k = min(k, self.buf.curr_capacity)
        return np.stack([self.search(key, k) for key in keys]) if len(keys) else np.zeros((0, k), np.int64)


class ApproxIndex(object):
    """Approximate kNN with an HNSW graph (hnswlib). Slots are the graph labels;
    adding an existing label replaces its vector in place (LRU replacement)."""

    kind = 'approx'
    M = 16
    EF_CONSTRUCTION = 100

    def __init__(self, buffer, ef=100):
        import hnswlib
        self.buf = buffer
        self.ef = ef
        self.index = hnswlib.Index(space='l2', dim=buffer.dimension)
        self.index.init_index(max_elements=min(buffer.capacity, 1024), ef_construction=self.EF_CONSTRUCTION,
                              M=self.M)
        self.index.set_num_threads(1)
        self.index.set_ef(ef)
        self.labels = set()

    def _grow(self, needed):
        size = self.index.get_max_elements()
        if needed > size:
            self.index.resize_index(min(self.buf.capacity, max(needed, 2 * size)))

    def set(self, slots, vectors, threads=1):
        slots = [int(s) for s in slots]
        self._grow(len(self.labels) + sum(1 for s in slots if s not in self.labels))
        self.index.set_num_threads(threads)
        self.index.add_items(np.ascontiguousarray(vectors, dtype=np.float32), slots)
        self.index.set_num_threads(1)
        self.labels.update(slots)

    def rebuild(self):
        n = self.buf.curr_capacity
        if n:   # e.g. after loading a checkpoint: build with all cores
            self.set(np.arange(n), self.buf.states[:n], threads=os.cpu_count() or 1)

    def search(self, key, k):
        n = len(self.labels)
        k = min(k, n)
        if self.ef < k:
            self.index.set_ef(k)
        labels, _ = self.index.knn_query(key.reshape(1, -1), k=k)
        if self.ef < k:
            self.index.set_ef(self.ef)
        return labels[0].astype(np.int64)

    def search_batch(self, keys, k):
        """k nearest stored rows of every key: (len(keys), min(k, stored)) int64."""
        k = min(k, len(self.labels))
        if len(keys) == 0 or k == 0:
            return np.zeros((len(keys), k), np.int64)
        if self.ef < k:
            self.index.set_ef(k)
        labels, _ = self.index.knn_query(np.ascontiguousarray(keys, dtype=np.float32), k=k)
        if self.ef < k:
            self.index.set_ef(self.ef)
        return labels.astype(np.int64)


def make_index(kind, buffer, ef=100):
    if kind == 'approx':
        if hnswlib_available():
            return ApproxIndex(buffer, ef)
        log.warning('hnswlib is not installed; using the exact kNN index (pip install hnswlib)')
        return ExactIndex(buffer)
    if kind == 'exact':
        return ExactIndex(buffer)
    raise ValueError('unknown kNN index %r (use one of %s)' % (kind, INDEX_KINDS))


# ---------------------------------------------------------------------- buffer
class LRU_KNN:
    """One kNN buffer (one per action) with least-recently-used replacement."""

    def __init__(self, capacity, dimension_result, index='exact', ef=100):
        self.capacity = capacity
        self.dimension = dimension_result
        # Projected states are float32 (the projection matrix is float32), so
        # float32 storage loses nothing and halves memory.
        self.states = np.zeros((capacity, dimension_result), dtype=np.float32)
        self.q_values = np.zeros(capacity)
        self.lru = np.zeros(capacity)
        self.curr_capacity = 0
        self.tm = 0.0
        self.index_kind = index
        self.ef = ef
        self._slots = {}          # hash(state bytes) -> slot, for exact matches
        self._index = make_index(index, self, ef)

    # ------------------------------------------------------------------ pickling
    def __getstate__(self):
        # Only the filled rows; the hash table and the index are rebuilt on load.
        n = self.curr_capacity
        return {'capacity': self.capacity, 'dimension': self.dimension,
                'states': self.states[:n].copy(), 'q_values': self.q_values[:n].copy(),
                'lru': self.lru[:n].copy(), 'curr_capacity': n, 'tm': self.tm,
                'index': self.index_kind, 'ef': self.ef}

    def __setstate__(self, d):
        # older checkpoints (KD-tree version) have no 'index' / 'ef'
        self.__init__(d['capacity'], d['dimension'], d.get('index', 'exact'), d.get('ef', 100))
        n = d['curr_capacity']
        self.states[:n] = d['states']
        self.q_values[:n] = d['q_values']
        self.lru[:n] = d['lru']
        self.curr_capacity = n
        self.tm = d['tm']
        self._rebuild()

    def _rebuild(self):
        self._slots = {}
        for i in range(self.curr_capacity):
            self._slots[hash(self.states[i].tobytes())] = i
        self._index.rebuild()

    def set_index(self, kind, ef=None):
        """Switch between 'exact' and 'approx' (rebuilds the index)."""
        ef = self.ef if ef is None else ef
        if kind == self.index_kind and ef == self.ef:
            return
        self.index_kind, self.ef = kind, ef
        self._index = make_index(kind, self, ef)
        self._index.rebuild()

    # ------------------------------------------------------------------ helpers
    def _touch(self, indices):
        """Mark entries as most recently used."""
        self.lru[indices] = self.tm
        self.tm += 0.01

    def find(self, key):
        """Slot of a stored state equal to ``key`` (float32) or None."""
        slot = self._slots.get(hash(key.tobytes()))
        if slot is not None and np.array_equal(self.states[slot], key):
            return slot
        return None

    # ------------------------------------------------------------------ queries
    def knn_value(self, key, knn):
        """Q estimate for one state (paper, Eq. 2): the stored value if the state
        is stored, otherwise the mean value of the k nearest stored states."""
        if self.curr_capacity == 0:
            return 0.0
        key = np.ascontiguousarray(key, dtype=np.float32)
        slot = self.find(key)
        if slot is not None:
            self._touch(slot)
            return self.q_values[slot]
        ind = self._index.search(key, min(knn, self.curr_capacity))
        self._touch(ind)
        return self.q_values[ind].mean()

    # ------------------------------------------------------------------ updates
    def update_batch(self, keys, values):
        """Apply Eq. 1 to many (state, return) pairs at once.

        Q(s,a) <- max(Q(s,a), R) for stored states, otherwise insert (s, R),
        removing the least recently used entry when the buffer is full.

        Returns counts: ``inputs`` pairs given, ``repeats_in_batch`` (same
        state twice in the batch), ``matched`` (state already stored: only its
        value is max-updated, no new entry), ``added`` (new entries) and
        ``replaced`` (added entries that overwrote the least recently used one).
        """
        keys = np.asarray(keys, dtype=np.float32).reshape(-1, self.dimension)
        values = np.asarray(values, dtype=np.float64).ravel()
        counts = {'inputs': len(keys), 'repeats_in_batch': 0, 'matched': 0, 'added': 0, 'replaced': 0}
        if len(keys) == 0:
            return counts

        # 1) The same state can be visited several times in one episode: keep
        #    only the largest return (sequential max-updates give the same result).
        uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        uniq_values = np.full(len(uniq), -np.inf)
        np.maximum.at(uniq_values, inverse, values)
        counts['repeats_in_batch'] = len(values) - len(uniq)
        keys, values = np.ascontiguousarray(uniq), uniq_values

        # 2) States that are already stored: max-update.
        found = np.array([-1 if s is None else s for s in (self.find(k) for k in keys)], dtype=np.int64)
        matched = found >= 0
        if matched.any():
            m_ind = found[matched]
            self.q_values[m_ind] = np.maximum(self.q_values[m_ind], values[matched])
            self._touch(m_ind)
            counts['matched'] = int(matched.sum())

        # 3) New states: fill free slots first, then replace LRU entries.
        new_keys = keys[~matched]
        new_values = values[~matched]
        n_new = len(new_keys)
        if n_new == 0:
            return counts
        if n_new > self.capacity:  # more new states than the buffer holds: keep only `capacity`
            new_keys, new_values = new_keys[:self.capacity], new_values[:self.capacity]
            n_new = self.capacity

        # free slots first ...
        n_free = min(self.capacity - self.curr_capacity, n_new)
        if n_free > 0:
            slots = np.arange(self.curr_capacity, self.curr_capacity + n_free)
            self._write(slots, new_keys[:n_free], new_values[:n_free])
            self.curr_capacity += n_free

        # ... then replace the least recently used entries. Entries written or
        # touched above have the newest timestamps, so they are not replaced.
        n_evict = n_new - n_free
        if n_evict > 0:
            slots = np.argpartition(self.lru[:self.curr_capacity], n_evict - 1)[:n_evict]
            for s in slots:                       # forget the replaced states
                h = hash(self.states[s].tobytes())
                if self._slots.get(h) == s:
                    del self._slots[h]
            self._write(slots, new_keys[n_free:], new_values[n_free:])

        counts['added'] = n_new
        counts['replaced'] = max(0, n_evict)
        return counts

    def _write(self, slots, keys, values):
        self.states[slots] = keys
        self.q_values[slots] = values
        self._touch(slots)
        for s, k in zip(slots, keys):
            self._slots[hash(k.tobytes())] = int(s)
        self._index.set(slots, keys)


class QECTable(object):
    """Q^EC(s, a) on projected states: one LRU_KNN buffer per action."""

    def __init__(self, num_actions, state_dimension, buffer_size, knn, index='exact', ef=100):
        self.knn = knn
        self.buffer_maximum_size = buffer_size
        self.ec_buffer = [LRU_KNN(buffer_size, state_dimension, index, ef) for _ in range(num_actions)]

    def set_index(self, kind, ef=None):
        for buf in self.ec_buffer:
            buf.set_index(kind, ef)

    @property
    def index_kind(self):
        return self.ec_buffer[0]._index.kind if self.ec_buffer else 'exact'

    def estimate(self, state, a):
        """Q_EC(s, a), paper Eq. 2."""
        return self.ec_buffer[a].knn_value(state, self.knn)

    def estimate_all(self, state):
        state = np.ascontiguousarray(state, dtype=np.float32)
        return np.array([buf.knn_value(state, self.knn) for buf in self.ec_buffer])

    def update_batch(self, states, actions, returns):
        """Paper Eq. 1 for a whole episode (projected states, actions, returns).
        Returns the summed counts of LRU_KNN.update_batch."""
        states = np.asarray(states)
        actions = np.asarray(actions)
        returns = np.asarray(returns)
        total = {'inputs': 0, 'repeats_in_batch': 0, 'matched': 0, 'added': 0, 'replaced': 0}
        for a in np.unique(actions):
            mask = actions == a
            for k, v in self.ec_buffer[a].update_batch(states[mask], returns[mask]).items():
                total[k] += v
        return total

    def update(self, state, a, r):
        """Paper Eq. 1 for one projected state."""
        return self.ec_buffer[a].update_batch(np.asarray(state)[None, :], [r])

    def sizes(self):
        return [buf.curr_capacity for buf in self.ec_buffer]
