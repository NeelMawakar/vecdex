# vecdex

A vector search engine written from scratch in C++20, with Python bindings and reproducible benchmarks.

**Status:** foundation, exact flat index, AVX2 kernels and HNSW build/search done; bindings, persistence and the rest not yet. [ROADMAP.md](ROADMAP.md) tracks progress.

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

Same validation and result ordering as `FlatIndex`. Not thread-safe yet. Recall is tested against `FlatIndex` on clustered synthetic data (2000 points, 24 dims, k=10, ef=100): at least 0.95 for L2 and cosine, 0.85 for inner product (the test bars, not measured results; speed and recall curves come with the benchmark item). Known weakness: hundreds of exact duplicate vectors fragment the graph; deduplicate before indexing. See [docs/DECISIONS.md](docs/DECISIONS.md).

Metrics are distances (smaller is nearer): `L2` is squared Euclidean, `InnerProduct` is `1 - dot`, `Cosine` is `1 - cos`.

## Distance kernels

`vecdex/kernels.hpp` exposes scalar and AVX2+FMA versions of three primitives (squared L2, dot, and dot with both norms). `best_kernels()` picks AVX2 at runtime with `__builtin_cpu_supports`, so one binary runs on any x86-64 CPU; only `src/kernels_avx2.cpp` is compiled with `-mavx2 -mfma`. Non-x86 builds fall back to scalar. `FlatIndex` uses the best kernels. No speed figures yet: those come with the benchmark item.

## Build and test

```
cmake -S . -B build            # Catch2 v3.5.2 is fetched from GitHub
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Sanitizers: add `-DVECDEX_SANITIZE=address` (AddressSanitizer + UBSan) or `-DVECDEX_SANITIZE=thread`. Warnings are errors. CI runs release, address and thread builds on Ubuntu 24.04.
