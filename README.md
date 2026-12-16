# vecdex

A vector search engine written from scratch in C++20, with Python bindings and reproducible benchmarks.

**Status:** foundation, exact flat index, AVX2 kernels and HNSW build/search done; Python bindings done; persistence (versioned, checksummed, memory-mapped files) done; concurrency done; deletes, benchmarks and the demo not yet. [ROADMAP.md](ROADMAP.md) tracks progress.

## The problem

Semantic search and recommendations need the nearest neighbors of a vector among very many. Comparing against every vector is exact but slow. vecdex implements the HNSW graph index to trade a little accuracy for a lot of speed, and measures that trade instead of claiming it.

## Design

```
Python (NumPy) -> bindings -> index (flat or HNSW) -> distance kernels (scalar, AVX2) -> memory-mapped file
```

- **Flat index:** exact search, used as the ground truth for every recall figure.
- **HNSW index:** a layered proximity graph, implemented from the paper by Malkov and Yashunin.
- **Distance kernels:** scalar and AVX2, chosen at runtime and tested against each other.
- **Storage:** a versioned file format with checksums, opened by memory mapping.
- **Benchmarks:** recall against queries per second, beside hnswlib on the same machine, including where hnswlib wins.

Stack: C++20, CMake, Catch2, nanobind, Python. Tested with address, undefined-behavior and thread sanitizers.

## Usage (C++)

```cpp
#include "vecdex/flat_index.hpp"
vecdex::FlatIndex idx(128, vecdex::Metric::Cosine);
idx.add(42, vec);                  // std::span<const float>, finite, |x| <= 1e15
auto hits = idx.search(query, 10); // nearest first, ties broken by smaller id
```

## Usage: HNSW (C++)

```cpp
#include "vecdex/hnsw_index.hpp"
vecdex::HnswIndex idx(128, vecdex::Metric::L2, {.m = 16, .ef_construction = 200, .seed = 42});
idx.add(42, vec);
auto hits = idx.search(query, 10, /*ef=*/100);  // larger ef: better recall, slower
```

Same validation and result ordering as `FlatIndex`. Recall is tested against `FlatIndex` on clustered synthetic data (2000 points, 24 dims, k=10, ef=100): at least 0.95 for L2 and cosine, 0.85 for inner product (the test bars, not measured results; speed and recall curves come with the benchmark item). Known weakness: hundreds of exact duplicate vectors fragment the graph; deduplicate before indexing. See [docs/DECISIONS.md](docs/DECISIONS.md).

Metrics are distances (smaller is nearer): `L2` is squared Euclidean, `InnerProduct` is `1 - dot`, `Cosine` is `1 - cos`.

## Distance kernels

`vecdex/kernels.hpp` exposes scalar and AVX2+FMA versions of three primitives (squared L2, dot, and dot with both norms). `best_kernels()` picks AVX2 at runtime with `__builtin_cpu_supports`, so one binary runs on any x86-64 CPU; only `src/kernels_avx2.cpp` is compiled with `-mavx2 -mfma`. Non-x86 builds fall back to scalar. `FlatIndex` uses the best kernels. No speed figures yet: those come with the benchmark item.

## Usage (Python)

```
pip install nanobind numpy pytest
cmake -S . -B build -DVECDEX_BUILD_PYTHON=ON && cmake --build build -j
PYTHONPATH=build/python python3 -c "import vecdex; print(vecdex.simd())"
```

```python
import numpy as np, vecdex
idx = vecdex.HnswIndex(128, "cosine", m=16, ef_construction=200)   # metric: "l2", "ip", "cosine"
idx.add(np.arange(len(x), dtype=np.uint64), x)                    # x: float32 (n, 128)
ids, dist = idx.search(queries, k=10, ef=100)                     # both shape (n_queries, k)
```

`vecdex.FlatIndex` has the same interface and gives exact answers. Inputs that are C-contiguous float32 (ids: uint64) are read in place; other dtypes or layouts are converted by nanobind, which copies. The index always keeps its own copy of what it stores. If fewer than k results exist, ids are padded with `2**64-1` and distances with `inf`. `add` is not atomic across a batch: rows before a rejected row stay added. Errors are `ValueError`/`TypeError`. The Python tests run under ctest when `VECDEX_BUILD_PYTHON=ON`.

## Concurrency

Both indexes are safe to use from several threads: any number of `search` calls may run while other threads `add` or `save`. Writers take turns. An HNSW `add` does its searching without blocking readers and only excludes them for the short step that publishes the new node and its link changes, so a search sees the index before or after a given add, never halfway. `FlatIndex::add` excludes readers for the whole (short) append. Reads wait for a queued writer, so in practice a stream of searches does not starve inserts (the gate is a plain mutex, so this is not a formal guarantee) (see docs/DECISIONS.md). Building is still one insert at a time: inserts do not run in parallel with each other.

Python: `idx.search(queries, k, threads=4)` splits the query batch over threads (`threads=0` uses every hardware thread; default 1). The GIL is released during `search` and `add`, so ordinary Python threads can search while another adds. Do not modify an array while it is being passed to `add` from another thread. The tests (`tests/test_concurrency.cpp`) run in CI under ThreadSanitizer. No scaling figures yet: they come with the benchmark item.

## Saving and loading

```python
idx.save("index.vdx")                       # written to index.vdx.tmp, fsynced, renamed
idx = vecdex.HnswIndex.load("index.vdx")    # or vecdex.FlatIndex.load; raises vecdex.FormatError if damaged
```

C++: `idx.save(path)` and `HnswIndex::load(path)` / `FlatIndex::load(path)` (throw `vecdex::IoError` / `vecdex::FormatError`). Loading memory-maps the file and verifies two CRC-32 checksums and the graph's structure before returning, so a truncated, corrupted or hand-edited file is rejected with `FormatError` rather than crashing a later search. Vectors are read from the mapping without copying; the HNSW graph is copied into memory; the first `add` on a loaded index copies the vectors out. A loaded HNSW index keeps the saved random state, so later inserts behave as if it had never been saved. Linux/POSIX only (uses `mmap`). Layout: [docs/FORMAT.md](docs/FORMAT.md). Overwriting a mapped file in place from another process is not supported; `save` replaces by rename, which is safe. Load time has not been measured yet.

## Build and test

```
cmake -S . -B build            # Catch2 v3.5.2 is fetched from GitHub
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Sanitizers: add `-DVECDEX_SANITIZE=address` (AddressSanitizer + UBSan) or `-DVECDEX_SANITIZE=thread`. Warnings are errors. CI runs release, address and thread builds on Ubuntu 24.04.
