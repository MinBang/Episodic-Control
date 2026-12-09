import pickle

import numpy as np
import pytest

from rl.episodic.qec_table import LRU_KNN, QECTable, hnswlib_available

D, K = 16, 5

KINDS = ['exact', 'approx'] if hnswlib_available() else ['exact']


@pytest.fixture(params=KINDS)
def kind(request):
    return request.param


class NaiveTable(object):
    """Reference: the paper's rules written as plainly as possible."""

    def __init__(self):
        self.keys, self.values = [], []

    def update(self, s, r):
        for i, k in enumerate(self.keys):
            if np.array_equal(k, s):
                self.values[i] = max(self.values[i], r)
                return
        self.keys.append(s.copy())
        self.values.append(r)

    def estimate(self, s, k):
        if not self.keys:
            return 0.0
        for i, key in enumerate(self.keys):
            if np.array_equal(key, s):
                return self.values[i]
        d = np.linalg.norm(np.array(self.keys, dtype=np.float64) - s, axis=1)
        nearest = np.argsort(d, kind='stable')[:k]
        return float(np.mean(np.array(self.values)[nearest]))


def test_matches_naive_reference_without_eviction(kind):
    rng = np.random.RandomState(0)
    pool = (rng.randn(200, D) * 100).astype(np.float32)
    buf, ref = LRU_KNN(10_000, D, kind), NaiveTable()
    for _ in range(15):
        idx = rng.randint(0, len(pool), rng.randint(3, 60))     # repeated states, like Atari
        keys, values = pool[idx], rng.rand(len(idx)) * 10
        buf.update_batch(keys, values)
        for s, r in zip(keys, values):
            ref.update(s, r)
        queries = np.vstack([pool[rng.randint(0, len(pool), 20)], (rng.randn(20, D) * 100).astype(np.float32)])
        for q in queries:
            assert buf.knn_value(q, K) == pytest.approx(ref.estimate(q, K))
    assert buf.curr_capacity == len(ref.keys)


def test_k_larger_than_buffer_averages_what_is_there(kind):
    buf = LRU_KNN(10, D, kind)
    assert buf.knn_value(np.zeros(D, np.float32), K) == 0.0
    buf.update_batch(np.eye(3, D, dtype=np.float32), [1.0, 2.0, 3.0])
    assert buf.knn_value(np.full(D, 9, np.float32), K) == pytest.approx(2.0)


def test_max_update_and_duplicates_in_one_batch(kind):
    buf = LRU_KNN(10, D, kind)
    a, b = np.ones(D, np.float32), np.zeros(D, np.float32)
    c = buf.update_batch(np.stack([a, a, b]), [1.0, 5.0, 2.0])
    assert c == {'inputs': 3, 'repeats_in_batch': 1, 'matched': 0, 'added': 2, 'replaced': 0}
    c = buf.update_batch(a[None], [3.0])    # lower return does not decrease the value
    assert c['matched'] == 1 and c['added'] == 0
    assert buf.curr_capacity == 2
    assert buf.knn_value(a, 3) == 5.0
    buf.update_batch(a[None], [7.0])
    assert buf.knn_value(a, 3) == 7.0


def test_least_recently_used_entry_is_replaced(kind):
    rng = np.random.RandomState(1)
    s = rng.randn(8, D).astype(np.float32)
    buf = LRU_KNN(5, D, kind)
    buf.update_batch(s[:5], np.arange(5.0))
    buf.knn_value(s[0], 1)
    buf.knn_value(s[1], 1)                  # 0 and 1 were used recently
    c = buf.update_batch(s[5:8], [50.0, 60.0, 70.0])
    assert c['added'] == 3 and c['replaced'] == 3
    kept = {tuple(x) for x in buf.states[:5]}
    assert {tuple(s[i]) for i in (0, 1, 5, 6, 7)} == kept


def test_partial_fill_and_eviction_in_one_batch_keeps_new_entries(kind):
    s = np.random.RandomState(2).randn(7, D).astype(np.float32)
    buf = LRU_KNN(5, D, kind)
    buf.update_batch(s[:3], [0.0, 1.0, 2.0])
    buf.update_batch(s[3:7], [3.0, 4.0, 5.0, 6.0])   # 2 free slots + 2 replacements
    kept = {tuple(x) for x in buf.states[:5]}
    assert all(tuple(s[i]) in kept for i in (3, 4, 5, 6))


def test_pickle_saves_only_filled_rows(kind):
    table = QECTable(4, D, 1_000_000, K, index=kind)
    rng = np.random.RandomState(3)
    for a in range(4):
        table.update_batch(rng.randn(50, D).astype(np.float32), [a] * 50, rng.rand(50))
    blob = pickle.dumps(table, protocol=pickle.HIGHEST_PROTOCOL)
    assert len(blob) < 1_000_000            # not 4 x 1M x 16 floats
    copy = pickle.loads(blob)
    q = rng.randn(D).astype(np.float32)
    assert np.allclose(copy.estimate_all(q), table.estimate_all(q))
    assert copy.sizes() == [50] * 4


def test_replaced_states_are_found_again_and_old_ones_forgotten(kind):
    rng = np.random.RandomState(4)
    s = rng.randn(30, D).astype(np.float32) * 10
    buf = LRU_KNN(10, D, kind)
    buf.update_batch(s[:10], np.arange(10.0))
    buf.update_batch(s[10:20], np.arange(10.0, 20.0))        # replaces everything ...
    buf.update_batch(s[20:30], np.arange(20.0, 30.0))        # ... twice
    assert all(buf.find(x) is None for x in s[:10])
    assert all(buf.find(x) is not None for x in s[20:30])
    for i in range(20, 30):                                 # stored states return their own value
        assert buf.knn_value(s[i], K) == float(i)
    # nearest neighbours only come from what is stored now
    stored = {tuple(x) for x in buf.states[:buf.curr_capacity]}
    ind = buf._index.search(rng.randn(D).astype(np.float32), K)
    assert all(tuple(buf.states[i]) in stored for i in ind) and len(set(ind.tolist())) == K


def test_approx_index_finds_most_true_neighbours():
    if not hnswlib_available():
        pytest.skip('hnswlib not installed')
    rng = np.random.RandomState(5)
    data = (rng.randn(5000, 32) * 10).astype(np.float32)
    exact, approx = LRU_KNN(10_000, 32, 'exact'), LRU_KNN(10_000, 32, 'approx')
    for b in (exact, approx):
        b.update_batch(data, np.zeros(5000))
    q = (rng.randn(100, 32) * 10).astype(np.float32)
    recall = np.mean([len(set(exact._index.search(x, 11)) & set(approx._index.search(x, 11))) / 11.0 for x in q])
    assert recall > 0.9


def test_old_kdtree_checkpoint_loads():
    # pickled state of the previous (KD-tree) version: no 'index' / 'ef'
    states = np.random.RandomState(6).randn(3, D).astype(np.float32)
    buf = LRU_KNN.__new__(LRU_KNN)
    buf.__setstate__({'capacity': 10, 'dimension': D, 'states': states, 'q_values': np.array([1.0, 2.0, 3.0]),
                      'lru': np.zeros(3), 'curr_capacity': 3, 'tm': 0.5})
    assert buf.index_kind == 'exact' and buf.knn_value(states[1], K) == 2.0
