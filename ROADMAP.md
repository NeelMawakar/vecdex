# Roadmap

Work goes in order. Each item ships with tests and documentation. Version 1 is complete; Version 2 is the current work.

## Version 1

- [x] **Foundation.** CMake project, Catch2, CI on Linux with address and undefined-behavior sanitizers.
- [x] **Flat index.** Exact top-k search for L2, inner product and cosine.
- [x] **Distance kernels.** AVX2 versions with runtime detection, tested against the scalar ones.
- [x] **HNSW build and search.** Insertion, neighbor selection and layered search, with recall tested against the flat index.
- [x] **Python bindings.** Build and search from NumPy arrays without needless copies. (Saving moved to Persistence, where the file format lives.)
- [x] **Persistence.** Save and load from Python and C++; versioned, checksummed, memory-mapped files. Corrupt or truncated files are rejected, with fuzz tests.
- [x] **Concurrency.** Parallel search, and inserts during search, clean under the thread sanitizer.
- [x] **Deletes and filters.** Tombstones and filtered search, with their effect on recall measured.
- [x] **Benchmarks.** One command that reproduces recall and speed curves beside hnswlib, with hardware and settings recorded.
- [x] **Demo.** Semantic search over an openly licensed text collection.
- [x] **Product quantization.** `PqIndex`: exhaustive search over compressed codes; no graph combination, persistence or Python binding yet.

## Version 2

Target: January 7. Version 1 matches hnswlib's recall but is 19 to 36 percent slower, and its compressed index is slower than an exact scan. Version 2 fixes what can be fixed, then handles data larger than memory.

- [ ] **Close the gap with hnswlib.** Profile first and record the cause. Then try memory layout, prefetching and cheaper visited checks one at a time, keeping only what measurably helps. Rerun the full benchmark and report it even if hnswlib still wins.
- [ ] **Fast compressed scan.** 4-bit codes scanned with AVX2 table lookups, tested against the scalar version, plus exact re-ranking of the best candidates.
- [ ] **Inverted file index (IVF-PQ).** Cluster the vectors and scan only the nearest lists. Curves of recall, speed and memory beside HNSW.
- [ ] **Compressed indexes everywhere.** Python bindings and checksummed, memory-mapped files for the compressed indexes, with the same fuzz tests as the others.
- [ ] **Search from disk.** A Vamana graph (DiskANN) that keeps compressed vectors in memory and the rest on disk. Report recall, latency and disk reads per query.
- [ ] **Parallel inserts.** Per-node locks so that several threads can build one graph, clean under the thread sanitizer, with build time and recall by thread count.
- [ ] **ARM NEON kernels.** Tested against the scalar versions on an ARM runner in CI.

## Later

- [ ] Benchmarks on openly licensed neural embeddings, once a source can be downloaded from the build environment
