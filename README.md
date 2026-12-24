# vecdex

A vector search engine written from scratch in C++20, with Python bindings and reproducible benchmarks.

**Status:** foundation, exact flat index, AVX2 kernels and HNSW build/search done; Python bindings done; persistence (versioned, checksummed, memory-mapped files) done; concurrency done; deletes and filtered search done; benchmarks done; demo done. Version 1 is complete. [ROADMAP.md](ROADMAP.md) tracks progress.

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

## Deletes and filtered search

```python
idx.remove(np.array([3, 7], dtype=np.uint64))          # -> number of ids that were present
ids, dist = idx.search(queries, k=10, ef=100, allow=allowed_ids)   # only these ids can be returned
idx = idx.compact()                                    # HnswIndex only: rebuild without deleted entries
```

C++: `remove(id)` (returns false if absent), and `search(query, k, ef, filter)` where `filter` is a `std::function<bool(uint64_t)>`; `FlatIndex::search(query, k, filter)`. `FlatIndex::remove` really deletes (the last vector takes its place). `HnswIndex::remove` writes a *tombstone*: the node stays in the graph, still routing searches, but is never returned, and `size()` no longer counts it (`deleted_count()` does). Its memory is only freed by `compacted()`, which re-inserts the live vectors into a new index. A deleted id can be added again. Tombstones are saved in the file (format version 2, see docs/FORMAT.md); a file with no deletions is still written as version 1.

A filtered HNSW search walks the graph through rejected vectors but counts only accepted ones towards `ef`. If a sample of 256 vectors suggests fewer than a quarter pass the filter, it scans the accepted vectors exactly instead. Measurements, with the commands, hardware and the unfavourable results, are in docs/DECISIONS.md. Run them yourself with `cmake -S . -B build -DVECDEX_BUILD_TOOLS=ON && cmake --build build --target measure_deletes && ./build/measure_deletes`.

## Demo: search the Python standard library by meaning

`demo/semsearch.py` indexes the docstrings of the public modules, classes, functions and methods of your installed Python standard library (about 3,700 entries; PSF license; read from your own Python and never copied into this repository) and answers free-text queries through `vecdex.HnswIndex` with cosine distance.

```
pip install nanobind numpy pytest
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DVECDEX_BUILD_PYTHON=ON && cmake --build build -j
export PYTHONPATH=build/python
python3 demo/semsearch.py build                      # a few seconds; writes demo/cache/ (git-ignored)
python3 demo/semsearch.py query run an external program and capture its output
python3 demo/evaluate.py                             # the measurements below
```

There are no pretrained weights and no network access. The embedding is latent semantic analysis (Deerwester et al., 1990), written for this project: TF-IDF vectors projected on their top singular directions, found by an eigendecomposition of the term-term Gram matrix accumulated in chunks. The honest limit: it only knows which words appear in the same docstrings, so it is much weaker than a neural embedding and cannot tell that "email" and "smtp" are related unless the corpus says so.

Measured on 2026-12-16 with `python3 demo/evaluate.py` (x86-64 Xeon-class VM with 4 cores and AVX2, Python 3.13.18, numpy 2.5.3, vecdex search with `threads=1`, M=16, ef_construction=200, ef=100, k=10, 3,757 documents). 30 queries and their accepted modules were written by hand and not tuned afterwards (the accepted sets are generous, e.g. `time` counts for a date query) in `demo/evaluate.py`; a hit means one of the top 10 belongs to an accepted module. With 30 queries one query is 3.3 points, so small differences mean nothing.

| method | hit@10 | HNSW recall@10 vs exact | ms/query |
|---|---|---|---|
| LSA dim 32 | 0.57 | 1.000 | 0.035 |
| LSA dim 64 | 0.67 | 1.000 | 0.044 |
| LSA dim 128 (default) | 0.87 | 1.000 | 0.074 |
| LSA dim 256 | 0.93 | 1.000 | 0.102 |
| plain TF-IDF, exact keyword match | 0.97 | n/a | n/a |

Plain keyword TF-IDF beat every LSA setting on this corpus, so the latent space did not help here; the demo shows vecdex serving a real corpus, not that LSA is a good retriever. HNSW matched exact search on all 30 queries, but at 3,757 vectors exact search is also fast, so this corpus does not show HNSW's speed advantage (see the benchmarks section for that). Misses at dim 128 include "read and write csv files" and "exact decimal arithmetic".

## Product quantization

`vecdex/pq.hpp` has `ProductQuantizer` (the codebooks) and `PqIndex` (exhaustive search over codes), after Jegou, Douze and Schmid, *Product quantization for nearest neighbor search*, TPAMI 2011. Each vector is cut into `m` pieces and each piece becomes one byte, the nearest of 256 k-means centroids (k-means++ seeding, Lloyd iterations, deterministic for a seed on one standard library). A query stays exact; per query a table of piece-to-centroid distances is built and each stored vector costs `m` lookups (asymmetric distance computation).

```cpp
#include "vecdex/pq.hpp"
vecdex::PqIndex idx(64, vecdex::Metric::L2, /*m=*/16);   // dim % m == 0
idx.train(sample);             // >= 256 vectors, row-major floats
idx.add(42, vec);
auto hits = idx.search(query, 10);
```

Limits: C++ only (no Python binding), not saved to disk, not thread safe, no exact re-ranking (the originals are not kept), and it scans every code rather than being combined with the HNSW graph. Distances are approximate. Measurements and what they show are in docs/DECISIONS.md; reproduce with `cmake -S . -B build -DVECDEX_BUILD_TOOLS=ON && cmake --build build --target measure_pq && ./build/measure_pq`.

## Concurrency

Both indexes are safe to use from several threads: any number of `search` calls may run while other threads `add` or `save`. Writers take turns. An HNSW `add` does its searching without blocking readers and only excludes them for the short step that publishes the new node and its link changes, so a search sees the index before or after a given add, never halfway. `FlatIndex::add` excludes readers for the whole (short) append. Reads wait for a queued writer, so in practice a stream of searches does not starve inserts (the gate is a plain mutex, so this is not a formal guarantee) (see docs/DECISIONS.md). Building is still one insert at a time: inserts do not run in parallel with each other.

Python: `idx.search(queries, k, threads=4)` splits the query batch over threads (`threads=0` uses every hardware thread; default 1). The GIL is released during `search` and `add`, so ordinary Python threads can search while another adds. Do not modify an array while it is being passed to `add` from another thread. The tests (`tests/test_concurrency.cpp`) run in CI under ThreadSanitizer. Scaling figures are in the Benchmarks section.

## Saving and loading

```python
idx.save("index.vdx")                       # written to index.vdx.tmp, fsynced, renamed
idx = vecdex.HnswIndex.load("index.vdx")    # or vecdex.FlatIndex.load; raises vecdex.FormatError if damaged
```

C++: `idx.save(path)` and `HnswIndex::load(path)` / `FlatIndex::load(path)` (throw `vecdex::IoError` / `vecdex::FormatError`). Loading memory-maps the file and verifies two CRC-32 checksums and the graph's structure before returning, so a truncated, corrupted or hand-edited file is rejected with `FormatError` rather than crashing a later search. Vectors are read from the mapping without copying; the HNSW graph is copied into memory; the first `add` on a loaded index copies the vectors out. A loaded HNSW index keeps the saved random state, so later inserts behave as if it had never been saved. Linux/POSIX only (uses `mmap`). Layout: [docs/FORMAT.md](docs/FORMAT.md). Overwriting a mapped file in place from another process is not supported; `save` replaces by rename, which is safe. Load time is in the Benchmarks section.

## Benchmarks

```
pip install numpy hnswlib nanobind pytest
cmake -S . -B build -DVECDEX_BUILD_PYTHON=ON && cmake --build build -j
PYTHONPATH=build/python python3 bench/run.py --data gauss       # about 2 minutes for n=50000
PYTHONPATH=build/python python3 bench/run.py --data clustered
```

`bench/run.py` builds vecdex and [hnswlib](https://github.com/nmslib/hnswlib) (pip, Apache-2.0, used only as the comparison) on the same data with the same M and ef_construction, sweeps `ef`, and writes the recall, queries per second, build time, thread scaling and save/load times to `bench/results/` together with the CPU, versions, command and commit. Ground truth is vecdex's exact `FlatIndex`, spot-checked against NumPy. The last run on this repository (2026-12-16, 4 vCPU Intel Xeon under Linux 6.18, n=50000, dim=64, L2, k=10, M=16, ef_construction=200, one query thread, median of three runs) is in [bench/results](bench/results). Headline, from those files:

| data | ef | vecdex recall@10 | vecdex QPS | hnswlib recall@10 | hnswlib QPS |
|---|---|---|---|---|---|
| Gaussian, no structure | 320 | 0.9630 | 2532 | 0.9604 | 3531 |
| 20 clusters | 80 | 0.9875 | 12044 | 0.9835 | 17334 |

At equal `ef` the recall of the two is within about 0.01 (vecdex slightly higher in most rows), but **vecdex is slower: 19 to 36 percent fewer queries per second than hnswlib in every row of both runs**, and its single-threaded build took 13 and 31 percent longer (11.9 s against 10.5 s on Gaussian data, 7.7 s against 5.9 s on clustered data). I have not profiled the gap, so I do not know the cause. Both runs use the same machine, but it is a shared virtual machine: the numbers vary by several percent between runs, and in one thread-scaling row vecdex's 4-thread throughput was 4.5 times its 1-thread figure on 4 vCPUs, which can only be noise or frequency/scheduling effects, not real superlinear scaling. Treat the thread tables as indicative only. Save and load of the 18.5 MB index took 0.07 s and 0.05 s.

## Build and test

```
cmake -S . -B build            # Catch2 v3.5.2 is fetched from GitHub
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Sanitizers: add `-DVECDEX_SANITIZE=address` (AddressSanitizer + UBSan) or `-DVECDEX_SANITIZE=thread`. Warnings are errors. CI runs release, address and thread builds on Ubuntu 24.04.
