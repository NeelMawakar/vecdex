import numpy as np
import pytest

import vecdex


def clustered(n, dim, seed):
    rng = np.random.default_rng(seed)
    centers = 4 * rng.standard_normal((20, dim))
    return (centers[np.arange(n) % 20] + rng.standard_normal((n, dim))).astype(np.float32)


def recall(truth, got):
    return np.mean([len(set(t) & set(g)) / len(t) for t, g in zip(truth, got)])


@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_hnsw_recall_against_flat(metric):
    data, queries = clustered(2000, 24, 1), clustered(100, 24, 2)
    ids = np.arange(2000, dtype=np.uint64) + 10
    flat, hnsw = vecdex.FlatIndex(24, metric), vecdex.HnswIndex(24, metric)
    flat.add(ids, data)
    hnsw.add(ids, data)
    assert len(flat) == len(hnsw) == 2000
    t_ids, _ = flat.search(queries, 10)
    h_ids, h_dist = hnsw.search(queries, 10, ef=100)
    assert h_ids.shape == h_dist.shape == (100, 10)
    assert h_ids.dtype == np.uint64 and h_dist.dtype == np.float32
    assert recall(t_ids, h_ids) >= 0.95
    assert np.all(np.diff(h_dist, axis=1) >= 0)


def test_exact_match_has_zero_distance():
    data = clustered(200, 8, 3)
    idx = vecdex.FlatIndex(8)
    idx.add(np.arange(200, dtype=np.uint64), data)
    ids, dist = idx.search(data[5:6], 1)
    assert ids[0, 0] == 5 and dist[0, 0] == 0


def test_short_results_are_padded():
    idx = vecdex.HnswIndex(2)
    idx.add(np.array([7], dtype=np.uint64), np.array([[1, 1]], dtype=np.float32))
    ids, dist = idx.search(np.zeros((1, 2), dtype=np.float32), 3)
    assert ids[0, 0] == 7 and ids[0, 1] == ids[0, 2] == 2**64 - 1
    assert np.isinf(dist[0, 1:]).all()


def test_empty_index_and_zero_queries():
    idx = vecdex.HnswIndex(4)
    ids, dist = idx.search(np.zeros((2, 4), dtype=np.float32), 5)
    assert (ids == 2**64 - 1).all() and np.isinf(dist).all()
    ids, dist = idx.search(np.zeros((0, 4), dtype=np.float32), 5)
    assert ids.shape == (0, 5)


def test_non_contiguous_and_float64_inputs_work():
    data = clustered(100, 8, 4)
    idx = vecdex.FlatIndex(8)
    idx.add(np.arange(100, dtype=np.uint64), np.asfortranarray(data))  # converted, not rejected
    a, _ = idx.search(data[:3].astype(np.float64), 4)
    b, _ = idx.search(data[:3], 4)
    assert (a == b).all()


def test_input_is_not_modified_and_index_owns_a_copy():
    data = clustered(50, 8, 5)
    before = data.copy()
    idx = vecdex.FlatIndex(8)
    idx.add(np.arange(50, dtype=np.uint64), data)
    data[:] = 0  # mutate caller's array afterwards
    ids, dist = idx.search(before[3:4], 1)
    assert ids[0, 0] == 3 and dist[0, 0] == 0


def test_results_do_not_alias_between_calls():
    idx = vecdex.FlatIndex(2)
    idx.add(np.arange(3, dtype=np.uint64), np.eye(3, 2, dtype=np.float32))
    a, _ = idx.search(np.array([[1, 0]], dtype=np.float32), 1)
    b, _ = idx.search(np.array([[0, 1]], dtype=np.float32), 1)
    assert a[0, 0] == 0 and b[0, 0] == 1


@pytest.mark.parametrize("cls", [vecdex.FlatIndex, vecdex.HnswIndex])
def test_errors(cls):
    idx = cls(3)
    ok = np.ones((2, 3), dtype=np.float32)
    ids = np.array([1, 2], dtype=np.uint64)
    with pytest.raises(ValueError):
        idx.add(ids, np.ones((2, 4), dtype=np.float32))  # wrong dim
    with pytest.raises(ValueError):
        idx.add(ids[:1], ok)  # length mismatch
    bad = ok.copy()
    bad[1, 0] = np.nan
    with pytest.raises(ValueError):
        idx.add(ids, bad)
    assert len(idx) == 1  # documented: rows before the bad one stay added
    with pytest.raises(ValueError):
        idx.add(np.array([1], dtype=np.uint64), ok[:1])  # duplicate id
    with pytest.raises(ValueError):
        idx.search(np.ones((1, 5), dtype=np.float32), 1)
    with pytest.raises(TypeError):
        idx.add(ids, np.ones(3, dtype=np.float32))  # 1-D, not 2-D
    with pytest.raises(ValueError):
        cls(3, "euclid")
    with pytest.raises(ValueError):
        cls(0)


def test_module_info():
    assert vecdex.simd() in ("scalar", "avx2")
    assert vecdex.__version__.count(".") == 2
