# Roadmap

Work goes in order. Each item ships with tests and documentation. The project is finished when everything under "Version 1" is checked.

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

## Later

- [x] Product quantization (`PqIndex`: exhaustive ADC search over codes; no graph combination, persistence or Python binding yet)
- [ ] ARM NEON kernels
