# vecdex

A vector search engine written from scratch in C++20, with Python bindings and reproducible benchmarks.

**Status:** foundation and exact flat index built; HNSW not yet. [ROADMAP.md](ROADMAP.md) tracks progress.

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
idx.add(42, vec);                  // std::span<const float>, finite values only
auto hits = idx.search(query, 10); // nearest first, ties broken by smaller id
```

Metrics are distances (smaller is nearer): `L2` is squared Euclidean, `InnerProduct` is `1 - dot`, `Cosine` is `1 - cos`.

## Build and test

```
cmake -S . -B build            # Catch2 v3.5.2 is fetched from GitHub
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Sanitizers: add `-DVECDEX_SANITIZE=address` (AddressSanitizer + UBSan) or `-DVECDEX_SANITIZE=thread`. Warnings are errors. CI runs release, address and thread builds on Ubuntu 24.04.
