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


@pytest.mark.parametrize("cls", [vecdex.FlatIndex, vecdex.HnswIndex])
def test_save_and_load_round_trip(cls, tmp_path):
    x = clustered(300, 16, 1)
    q = clustered(20, 16, 2)
    idx = cls(16, "cosine")
    idx.add(np.arange(300, dtype=np.uint64) + 10, x)
    path = str(tmp_path / "index.vdx")
    idx.save(path)
    loaded = cls.load(path)
    assert len(loaded) == 300 and loaded.dim == 16
    a_ids, a_dist = idx.search(q, 5)
    b_ids, b_dist = loaded.search(q, 5)
    assert np.array_equal(a_ids, b_ids) and np.array_equal(a_dist, b_dist)
    loaded.add(np.array([5000], dtype=np.uint64), x[:1] + 1)  # still usable after loading
    assert len(loaded) == 301


def test_load_errors(tmp_path):
    with pytest.raises(OSError):
        vecdex.HnswIndex.load(str(tmp_path / "missing"))
    bad = tmp_path / "bad.vdx"
    bad.write_bytes(b"not an index at all" * 20)
    with pytest.raises(vecdex.FormatError):
        vecdex.HnswIndex.load(str(bad))
    with pytest.raises(ValueError):  # FormatError is a ValueError
        vecdex.FlatIndex.load(str(bad))
    idx = vecdex.HnswIndex(4)
    idx.add(np.arange(5, dtype=np.uint64), np.eye(5, 4, dtype=np.float32))
    good = tmp_path / "good.vdx"
    idx.save(str(good))
    data = bytearray(good.read_bytes())
    data[-5] ^= 0xFF
    bad.write_bytes(bytes(data))
    with pytest.raises(vecdex.FormatError, match="checksum"):
        vecdex.HnswIndex.load(str(bad))
    with pytest.raises(vecdex.FormatError, match="hnsw|kind|flat"):
        vecdex.FlatIndex.load(str(good))


@pytest.mark.parametrize("cls", [vecdex.FlatIndex, vecdex.HnswIndex])
def test_threaded_search_equals_serial(cls):
    x = clustered(500, 16, 1)
    q = clustered(100, 16, 2)
    idx = cls(16, "l2")
    idx.add(np.arange(500, dtype=np.uint64), x)
    a = idx.search(q, 5)
    for threads in (0, 2, 8):
        b = idx.search(q, 5, threads=threads)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_python_threads_search_while_adding():
    import threading
    x = clustered(1500, 16, 3)
    q = clustered(20, 16, 4)
    idx = vecdex.HnswIndex(16, "l2", m=8, ef_construction=50)
    idx.add(np.arange(50, dtype=np.uint64), x[:50])
    errors, stop = [], threading.Event()

    def reader():
        try:
            while not stop.is_set():
                ids, dist = idx.search(q, 5)
                assert ids.shape == (20, 5) and np.all(np.isfinite(dist))
        except Exception as e:  # pragma: no cover
            errors.append(e)

    ts = [threading.Thread(target=reader) for _ in range(3)]
    for t in ts:
        t.start()
    for lo in range(50, 1500, 100):
        idx.add(np.arange(lo, lo + 100, dtype=np.uint64)[: len(x[lo:lo + 100])], x[lo:lo + 100])
    stop.set()
    for t in ts:
        t.join()
    assert not errors and len(idx) == 1500


def test_flat_remove_and_allow_are_exact():
    data, queries = clustered(500, 16, 3), clustered(20, 16, 4)
    ids = np.arange(500, dtype=np.uint64)
    flat = vecdex.FlatIndex(16)
    flat.add(ids, data)
    assert flat.remove(np.array([0, 1, 2, 9999], dtype=np.uint64)) == 3
    assert len(flat) == 497
    got, _ = flat.search(queries, 5)
    assert not np.isin(got, [0, 1, 2]).any()
    even = ids[ids % 2 == 0]
    got, _ = flat.search(queries, 5, allow=even)
    assert (got % 2 == 0).all()
    # allow with no matching ids: every slot is padding
    got, dist = flat.search(queries[:1], 3, allow=np.array([10**9], dtype=np.uint64))
    assert (got == np.iinfo(np.uint64).max).all() and np.isinf(dist).all()


def test_hnsw_remove_compact_and_save(tmp_path):
    data, queries = clustered(1500, 16, 5), clustered(40, 16, 6)
    ids = np.arange(1500, dtype=np.uint64)
    h = vecdex.HnswIndex(16, m=12, ef_construction=100)
    h.add(ids, data)
    gone = ids[ids % 3 == 0]
    assert h.remove(gone) == 500
    assert len(h) == 1000 and h.deleted == 500
    got, _ = h.search(queries, 10, ef=100)
    assert not (got % 3 == 0).any()

    live = vecdex.FlatIndex(16)
    keep = ids[ids % 3 != 0]
    live.add(keep, data[keep])
    truth, _ = live.search(queries, 10)
    assert recall(truth, got) >= 0.9

    path = str(tmp_path / "h.vdx")
    h.save(path)
    loaded = vecdex.HnswIndex.load(path)
    assert len(loaded) == 1000 and loaded.deleted == 500
    again, _ = loaded.search(queries, 10, ef=100)
    assert (again == got).all()

    c = h.compact()
    assert len(c) == 1000 and c.deleted == 0
    comp, _ = c.search(queries, 10, ef=100)
    assert recall(truth, comp) >= 0.9

    # filtered search only returns allowed ids
    allowed = ids[ids % 5 == 1]
    got, _ = h.search(queries, 5, ef=100, allow=allowed)
    valid = got[got != np.iinfo(np.uint64).max]
    assert valid.size > 0 and (valid % 5 == 1).all()
