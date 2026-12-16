#!/usr/bin/env python3
"""Recall/speed curves for vecdex HNSW beside hnswlib.

    pip install numpy hnswlib nanobind
    cmake -S . -B build -DVECDEX_BUILD_PYTHON=ON && cmake --build build -j
    PYTHONPATH=build/python python3 bench/run.py [--n 50000] [--dim 64] [--data gauss|clustered]

Both libraries get the same data, M, ef_construction and metric (L2), single-threaded
queries. Ground truth is vecdex's exact FlatIndex, cross-checked against NumPy on a sample.
Writes bench/results/<name>.md and .json with the hardware, versions and settings.
"""
import argparse, importlib.metadata, tempfile, json, os, platform, re, statistics, subprocess, sys, time, datetime
import numpy as np
import hnswlib
import vecdex


def make_data(kind, n, dim, seed):
    rng = np.random.default_rng(seed)
    if kind == "gauss":  # no cluster structure: a hard case for graph search
        return rng.standard_normal((n, dim), dtype=np.float32)
    centers = 4 * np.random.default_rng(123).standard_normal((20, dim))
    return (centers[np.arange(n) % 20] + rng.standard_normal((n, dim))).astype(np.float32)


def cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def timed(fn, repeats):
    """Median wall-clock seconds over `repeats` runs, and the last result."""
    times, out = [], None
    for _ in range(repeats):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times), out


def recall(truth, got):
    return float(np.mean([len(set(t) & set(g)) / len(t) for t, g in zip(truth, got)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--ef-construction", type=int, default=200)
    ap.add_argument("--ef", type=int, nargs="+", default=[10, 20, 40, 80, 160, 320])
    ap.add_argument("--data", choices=["gauss", "clustered"], default="gauss")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results"))
    a = ap.parse_args()

    data = make_data(a.data, a.n, a.dim, 1)
    queries = make_data(a.data, a.queries, a.dim, 2)
    ids = np.arange(a.n, dtype=np.uint64)

    flat = vecdex.FlatIndex(a.dim, "l2")
    flat.add(ids, data)
    truth, _ = flat.search(queries, a.k, threads=0)
    # independent check of the ground truth on 50 queries
    for qi in range(50):
        d = ((data - queries[qi]) ** 2).sum(1)
        assert set(np.argsort(d)[: a.k]) == set(truth[qi].tolist()) or abs(
            np.sort(d)[a.k - 1] - np.sort(d)[a.k]) < 1e-3, "ground truth disagrees with NumPy"

    t = time.perf_counter()
    vx = vecdex.HnswIndex(a.dim, "l2", m=a.m, ef_construction=a.ef_construction)
    vx.add(ids, data)
    vx_build = time.perf_counter() - t

    t = time.perf_counter()
    hl = hnswlib.Index(space="l2", dim=a.dim)
    hl.init_index(max_elements=a.n, M=a.m, ef_construction=a.ef_construction, random_seed=42)
    hl.add_items(data, ids.astype(np.int64), num_threads=1)
    hl_build = time.perf_counter() - t

    rows = []
    for ef in a.ef:
        s, (vi, _) = timed(lambda: vx.search(queries, a.k, ef=ef, threads=1), a.repeats)
        vrow = {"lib": "vecdex", "ef": ef, "recall": recall(truth, vi), "qps": a.queries / s}
        hl.set_ef(ef)
        s, (hi, _) = timed(lambda: hl.knn_query(queries, k=a.k, num_threads=1), a.repeats)
        hrow = {"lib": "hnswlib", "ef": ef, "recall": recall(truth, hi), "qps": a.queries / s}
        rows += [vrow, hrow]
        print(f"ef={ef:4d}  vecdex recall {vrow['recall']:.4f} {vrow['qps']:9.0f} qps | "
              f"hnswlib recall {hrow['recall']:.4f} {hrow['qps']:9.0f} qps", flush=True)

    # Thread scaling at one ef (the smallest ef that gave vecdex recall >= 0.95, else the largest).
    ef_t = next((r["ef"] for r in rows if r["lib"] == "vecdex" and r["recall"] >= 0.95), a.ef[-1])
    scaling = []
    for th in sorted({1, 2, os.cpu_count() or 1}):
        hl.set_ef(ef_t)
        sv, _ = timed(lambda: vx.search(queries, a.k, ef=ef_t, threads=th), a.repeats)
        sh, _ = timed(lambda: hl.knn_query(queries, k=a.k, num_threads=th), a.repeats)
        scaling.append({"threads": th, "ef": ef_t, "vecdex_qps": a.queries / sv, "hnswlib_qps": a.queries / sh})
        print("threads", scaling[-1], flush=True)

    # Save / load (vecdex only; hnswlib has its own format, not compared).
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "i.vdx")
        t = time.perf_counter(); vx.save(path); save_s = time.perf_counter() - t
        size_mb = os.path.getsize(path) / 1e6
        t = time.perf_counter(); loaded = vecdex.HnswIndex.load(path); load_s = time.perf_counter() - t
        same = bool((loaded.search(queries[:100], a.k, ef=ef_t)[0] == vx.search(queries[:100], a.k, ef=ef_t)[0]).all())
        assert same, "loaded index answers differently"
        del loaded

    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    meta = {
        "date": datetime.date.today().isoformat(), "command": " ".join(["python3"] + sys.argv),
        "cpu": cpu_name(), "logical_cpus": os.cpu_count(), "kernel": platform.release(),
        "python": platform.python_version(), "numpy": np.__version__,
        "hnswlib": importlib.metadata.version("hnswlib"),
        "vecdex_commit": commit, "vecdex_simd": vecdex.simd(),
        "n": a.n, "dim": a.dim, "queries": a.queries, "k": a.k, "m": a.m,
        "ef_construction": a.ef_construction, "data": a.data, "repeats": a.repeats,
        "build_seconds": {"vecdex": vx_build, "hnswlib": hl_build},
        "save_seconds": save_s, "load_seconds": load_s, "file_mb": size_mb, "scaling": scaling,
    }
    os.makedirs(a.out, exist_ok=True)
    name = f"{a.data}_n{a.n}_d{a.dim}"
    json.dump({"meta": meta, "rows": rows}, open(os.path.join(a.out, name + ".json"), "w"), indent=1)
    with open(os.path.join(a.out, name + ".md"), "w") as f:
        f.write(f"Run on {meta['date']}, {meta['cpu']} ({meta['logical_cpus']} logical CPUs), kernel {meta['kernel']}, "
                f"vecdex commit {commit} (kernels: {meta['vecdex_simd']}), hnswlib {meta['hnswlib']}.\n\n"
                f"Command: `{meta['command']}`. Data: {a.data}, n={a.n}, dim={a.dim}, L2, {a.queries} queries, "
                f"k={a.k}, M={a.m}, ef_construction={a.ef_construction}, one query thread, median of {a.repeats} runs.\n\n"
                f"Build (one thread): vecdex {vx_build:.1f} s, hnswlib {hl_build:.1f} s.\n\n"
                "| ef | vecdex recall@10 | vecdex QPS | hnswlib recall@10 | hnswlib QPS |\n|---|---|---|---|---|\n")
        for v, h in zip(rows[::2], rows[1::2]):
            f.write(f"| {v['ef']} | {v['recall']:.4f} | {v['qps']:.0f} | {h['recall']:.4f} | {h['qps']:.0f} |\n")
        f.write(f"\nQuery threads at ef={ef_t} (`threads=` / `num_threads=`):\n\n| threads | vecdex QPS | hnswlib QPS |\n|---|---|---|\n")
        for s in scaling:
            f.write(f"| {s['threads']} | {s['vecdex_qps']:.0f} | {s['hnswlib_qps']:.0f} |\n")
        f.write(f"\nvecdex save {save_s:.2f} s, load (mmap, checksums, graph copy) {load_s:.2f} s, file {size_mb:.1f} MB; a loaded index returned identical results on 100 queries.\n")
    print(open(os.path.join(a.out, name + ".md")).read())


if __name__ == "__main__":
    main()
