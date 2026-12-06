# vecdex

A vector search engine written from scratch in C++20, with Python bindings and reproducible benchmarks.

**Status:** designed, not built yet. [ROADMAP.md](ROADMAP.md) tracks progress.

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
