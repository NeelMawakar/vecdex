# Design decisions

## Build: CMake with FetchContent for Catch2
No vendored test framework and no package manager: one pinned tag (v3.5.2) is fetched at configure time. Trade-off: first configure needs network access.

## Sanitizers as a CMake option
`VECDEX_SANITIZE=address|thread` applies flags to the library and tests together, since mixing instrumented and plain code gives false reports. ASan and TSan cannot be combined, so CI runs them as separate matrix jobs. UBSan is set to abort (`-fno-sanitize-recover`) so a failure fails the test.

## Warnings as errors
`-Wall -Wextra -Wpedantic -Wconversion -Werror` on our own targets only (not Catch2). `-Wconversion` catches silent int/float/size_t narrowing, which matters for index arithmetic.

## Every metric is a distance, smaller is nearer
NaN, infinity and values above 1e15 in magnitude are rejected, so squared sums cannot overflow float (found by review: 1e20 components made cosine report distance 1). Tiny vectors whose squared norm underflows count as zero vectors for cosine.

Inner product is returned as `1 - dot` so that one ordering, one heap and one recall check serve all three metrics. Trade-off: the reported value for inner product is not the raw dot product. L2 is squared, since the square root does not change order and costs time.

## Flat search uses a bounded heap, with deterministic ties
Top-k via a size-k heap is O(n log k) instead of sorting all n. Ties go to the smaller id, so the flat index can serve as an exact oracle: HNSW recall tests compare against a unique answer. Cosine of a zero vector is defined as distance 1 (unrelated) rather than NaN, which would poison comparisons. NaN, infinity and huge values are rejected at insert and query for the same reason (see below).

## Runtime dispatch, with one file compiled for AVX2
Compiling the whole library with `-mavx2` would crash on older CPUs, and `-march=native` would make binaries non-portable. Instead only `kernels_avx2.cpp` gets `-mavx2 -mfma`, and a function table is chosen once via `__builtin_cpu_supports`. Cost: one indirect call per distance, which is small next to a 128+ dimension loop but is not free for tiny vectors.

## Kernels are tested against double precision, not bit-equality with scalar
FMA and a different summation order change rounding, so AVX2 and scalar results differ in the last bits. Tests compare to a double-precision reference with a tolerance proportional to the sum of absolute terms (which bounds float rounding error), for every length 0..70 and several larger ones, at misaligned offsets. The plain-loop `vecdex::distance` in `metric.cpp` stays as an independent reference.

## Four accumulators in the unrolled loops
FMA has multi-cycle latency; one accumulator would serialise the loop. Four independent ones keep the pipeline full. `dot_norms` uses one accumulator per quantity (three) since it already has independent chains.

## HNSW: heuristic neighbour selection, seeded levels, exception-safe insert
Follows Malkov and Yashunin: levels are `floor(-ln U / ln M)`, layer 0 allows `2M` links, upper layers `M`, and links are chosen with the diversity heuristic (Algorithm 4) with keepPrunedConnections. The heuristic costs extra distance computations at build time but keeps links pointing in different directions on clustered data instead of only inside one cluster. Deviation from Algorithm 1: only the nearest element, not the whole result set, is the entry point for the next layer down (the choice hnswlib makes too, as I remember it; not checked here). Levels come from a seeded `mt19937_64`, so the same seed and insertion order build the same graph (tested). `add` has the strong exception guarantee by construction: new links and every shrunk neighbour list are computed into locals first, then committed; the RNG state is restored on failure. This is reasoned, not tested with a failing allocator. Search allocates its visited array per query (O(n) memset, keeps `search` const and re-entrant); build reuses one epoch-stamped buffer so insertion does not pay O(n) per layer.

Known limitation: with hundreds of exact duplicates, every new duplicate links to the same earliest nodes (ties break by index), those hubs hit their degree cap, and a search reaches only a fraction of the duplicates (34 of 300 in a local run of a test like the one in `test_hnsw_index.cpp`, since removed because it asserted nothing durable). Deduplicate before indexing. Inner product is not a true metric, so graph search is less accurate there and its recall bar in tests is lower.

## Python bindings: nanobind, GIL held, no atomic batches
nanobind gives zero-copy reads of NumPy arrays through `ndarray` with a small binary and few lines of glue, and it is one pip package. Searches keep the GIL: `HnswIndex::add` is not thread-safe, and releasing the GIL in `search` would let another Python thread call `add` at the same time. Releasing it comes with the concurrency item. A batch `add` is not rolled back on a bad row, because doing so would need a delete operation that does not exist yet (deletes are a later item); the behaviour is documented and tested. Results are fresh NumPy arrays that own their memory via capsules. The build is a CMake option rather than a pip-installable package; packaging and publishing are left to the owner.

## Persistence: one file, mmap for vectors, a graph rebuilt in memory
The vectors are the bulk of an index, so `load` maps the file and uses them in place (`VectorStore` points into the mapping; the first `add` copies them out, so a loaded index is fully mutable without surprising aliasing). The HNSW graph is *not* used in place: it is stored as variable-length lists and is copied into the same `vector<vector<vector<Node>>>` the builder uses. A flat adjacency array would allow zero-copy graph loading, but it would make `add` rewrite the structure and it was not worth the second code path yet. Consequence: loading costs time proportional to the number of links, and the checksum pass reads the whole file, so the mapping saves memory and a copy of the vectors but does not make loading instant. I have not measured load times; the benchmark item will.

Writing goes to `path.tmp`, `fsync`, then `rename`. A crash leaves either the old file or the new one, and replacing a file that another index has mapped is safe (the old inode lives on until unmapped). Truncating or overwriting a mapped file in place from outside would raise SIGBUS on access; that is documented, not defended against.

Two checksums (header, payload) with CRC-32 rather than a hash: the aim is detecting accidental damage, not an adversary, and a CRC detects every burst of up to 32 bits, so the "any single changed byte is rejected" property follows from the CRC, and the test checks every position with three masks. Because a CRC says nothing about a file that was written wrongly, load also validates the graph's structure (see docs/FORMAT.md), which is what keeps a corrupt file from causing out-of-bounds reads in `search`. The fuzz test recomputes the checksums after mutating bytes so that those structural checks are what get exercised; under AddressSanitizer an unchecked field would fail the test.

The random engine state is saved as text so the sequence of levels continues exactly after a load (tested by adding the same vectors to the original and the loaded index and getting identical results). The cost is that the text format is a property of the standard library; a position greater than 312 would make libstdc++'s engine read out of bounds, so the loader parses and bounds-checks it itself before handing it to the stream operator.

Saving writes to a unique `mkstemp` file beside the target, so concurrent saves to one path cannot interleave; the last rename wins. The directory is fsynced after the rename (best effort). Found by review: section lengths in the header were not range-checked, so lengths chosen to wrap around u64 passed the layout check with recomputed checksums; each is now bounded by the file size first, and a regression test builds exactly that header.

## Concurrency: one lock per index, a single writer, readers held out only at the commit
Chosen over per-node locking (as in hnswlib), which lets many inserts run at once but needs a lock per node, careful lock ordering when relinking neighbours, and is much harder to show correct. Here a writer mutex serialises `add`/`save`, so only writers ever change the graph; therefore an `add` can run its whole expensive search-and-select phase while searches continue, and takes the exclusive lock only to publish. Searches then see the index before or after each insert (argued from the lock, not directly tested: the tests check well-formed results and TSan cleanliness), which is also why a build with live readers is identical to a serial build (tested). Trade-off: insert throughput does not scale with threads; search throughput does. `size()`, `max_level()` and the degree statistics take the shared lock too, since they read data a commit changes.

glibc's `pthread_rwlock` prefers readers. With four threads searching in a loop the writer never got in: the first version of the concurrency test ran for 14 CPU-minutes without finishing. `FairSharedMutex` (storage.hpp) puts a gate in front: a writer holds the gate while it waits for current readers to leave, and new readers queue behind it. With the gate the whole test suite ran in about 6 seconds (release build, this machine, 2026-12-16). Cost: every search locks and unlocks an uncontended mutex first, a few tens of nanoseconds that I have not measured.

Python: `search` and `add` release the GIL. A caller who changes the NumPy array during `add` from another thread would race; documented rather than defended against (copying every batch would cost more than it protects).

Review notes: `FlatIndex::save` first took only the shared lock, so a queued `add` held the reader gate and stalled every search for the length of the save (reviewer measured ~3 s on a 600k x 128 index); saves and adds now queue on the writer mutex first, as HNSW already did. A moved-from index has no lock and is documented as unusable. The Python threading test would pass even if the GIL were still held, so it checks correctness only, not overlap.

## Deletes: real removal in the flat index, tombstones in HNSW
`FlatIndex` is a plain array, so `remove` moves the last vector into the hole (O(dim)) and the answer is exactly what an index that never held the vector would give (tested against such an index). HNSW cannot do that. Unlinking a node would leave its neighbours with lost links and would need re-selection of every node that pointed at it (the paper does not describe deletion; hnswlib marks nodes deleted, as here). So `HnswIndex::remove` sets a flag: the node keeps routing searches, is never returned and is not counted by `size()`. The price is that memory and graph size do not shrink and search touches dead nodes; `compacted()` rebuilds into a new index when that matters. It is a full rebuild by design: simple, and it restores the same quality as a fresh build. Re-adding a deleted id creates a new node, so a file may hold one id several times, once live and the rest deleted; load checks that live ids are unique.

The graph search treats rejected nodes (deleted or filtered out) like this: they are pushed onto the candidate queue, so the walk continues through them, but are not put in the result set and do not count against `ef`. Without that, a result set of size `ef` could fill with dead nodes and return fewer than `k` live ones. A removed id must not appear in any search that starts after `remove` returns: `remove` takes the exclusive lock (tested with readers running).

Persistence: tombstones need a new section, so there is a format version 2. It is written only when something is deleted, so existing files and fresh indexes still use version 1 (and are readable by old builds). The bitmap is validated: exact length, zero padding bits, no flat-index deletions.

## Filtered search: walk the graph, but scan when the filter is selective
Filter is a callback on the id, so any predicate works (the Python `allow=` argument builds a set from an array). Walking the graph through rejected nodes gives high recall, but a filter that passes a fraction `p` of vectors needs roughly `ef / p` distance computations before `ef` accepted ones turn up. Measured before adding the fallback (below): at 0.93% accepted, 1560 µs per query against 57 µs for an exact scan of the accepted vectors; at 0.1%, 5107 µs against 54 µs. So `search` samples 256 evenly spaced live nodes, estimates `p`, and scans the accepted vectors exactly when fewer than a quarter pass (measured with ef=50: the scan wins clearly at 10% and ties at 50%; with ef=200 it already wins about 2x at 50%; 25% itself was not measured, and the rule ignores `ef`, so it is a judgement, not a fitted optimum). The estimate costs 256 filter calls per query, and a filter correlated with position in the id order could fool the sample (the step is made odd so that "id % 4 == 0" does not line up with it, but nothing more); that only costs speed, since both paths are correct.

Measured with `tools/measure_deletes.cpp` (`./build/measure_deletes`, defaults n=20000, dim=32, 20 Gaussian clusters, 200 queries, k=10, M=16, ef_construction=200, L2; single thread; Release build; 4 vCPU "Intel Xeon Processor" under Linux 6.18, g++ 13.3; 2026-12-16; µs are wall-clock per query):

| deleted | recall@10 ef=50 | µs ef=50 | recall@10 ef=200 | µs ef=200 | compacted recall ef=50 | compacted µs ef=50 |
|---|---|---|---|---|---|---|
| 0% | 0.999 | 47 | 1.000 | 142 | 0.999 | 47 |
| 10% | 0.998 | 79 | 1.000 | 188 | 0.999 | 40 |
| 30% | 1.000 | 72 | 1.000 | 165 | 0.999 | 36 |
| 50% | 1.000 | 84 | 1.000 | 181 | 1.000 | 30 |
| 70% | 1.000 | 97 | 1.000 | 212 | 1.000 | 24 |
| 90% | 1.000 | 172 | 1.000 | 569 | 1.000 | 13 |

| ids accepted | recall@10 ef=50 | µs ef=50 | recall@10 ef=200 | µs ef=200 | exact scan µs |
|---|---|---|---|---|---|
| 100% | 0.999 | 48 | 1.000 | 159 | 148 |
| 50% | 1.000 | 110 | 1.000 | 251 | 112 |
| 10% (scan) | 1.000 | 77 | 1.000 | 75 | 66 |
| 0.93% (scan) | 1.000 | 60 | 1.000 | 60 | 57 |
| 0.10% (scan) | 1.000 | 57 | 1.000 | 58 | 55 |

What this does and does not show. Tombstones did *not* hurt recall here (0.998 at worst): the data is easy (clustered, 32 dimensions), the graph stays connected because dead nodes still route, and the cost shows up as time: at 90% deleted a query takes 172 µs against 13 µs on the compacted index, i.e. 13 times slower for the same answers. I have not tried harder data (high intrinsic dimension, deletions concentrated in one cluster), where recall may fall; the benchmark item should include that. The ids in the filter table were chosen at random, unrelated to position; a filter that keeps only one region of space is a different, harder case that is not measured. The "scan" rows are the fallback; the same filters on the graph walk, measured before the fallback existed on the same machine and data, took 188 µs (10%), 1560 µs (0.93%) and 5107 µs (0.1%) at ef=50 (that run was a different execution, so its other numbers differ by a few percent).

## Benchmarks: a script with the competitor as a pip package, unfavourable results kept
`bench/run.py` runs both libraries through their Python bindings in one process, so the comparison includes binding overhead on both sides (about the same: one batched call per timing, queries read in place). One query thread for the main curves, since throughput per core is what an algorithm change moves; thread scaling is a separate small table. The Gaussian set has no structure and is the hard case (recall 0.96 needs ef=320); the clustered set is the easy case. Results are committed (`bench/results/*.md` and `.json`) so the claims in the README can be checked against the files that produced them. Result: same recall as hnswlib at the same `ef`, but 19 to 36 percent lower throughput, which I have not investigated (candidate causes I have not tested: the `std::function`-free but still per-call allocation of the visited buffer in `search`, `priority_queue` instead of a flat heap, no prefetching, a lock acquisition per search). The recall equality is expected since both implement the paper's algorithm with the same heuristics, but they are not bit-identical (different random level draws), so differences of 0.01 are not meaningful.

## Demo: LSA over the standard library's docstrings, with no downloaded data or weights
The sandbox has no network and the project forbids unlicensed or large data, so the demo reads the docstrings from the Python installation (PSF license) at build time and commits none of it. Neural embedding weights were not available, so the embedding is latent semantic analysis written from the 1990 paper. The singular vectors come from `eigh` of the chunked Gram matrix X^T X over at most 4,096 terms (those in at least 3 documents; 2,544 on this corpus), which gives the same subspace as an SVD of X without holding X in memory; I checked once against a full SVD on this corpus and the 128-dimensional subspaces agreed to about 6e-8 (not covered by a test). Singular values around rank 128 are nearly equal (2.463 vs 2.456), so the exact cut at 128 is somewhat arbitrary. Documents with no known word get a zero vector, which cosine distance cannot handle, so they are left out of the index; queries with no known word return nothing. Result: plain TF-IDF beat LSA on the 30-query check (0.97 vs 0.87 hit@10 at dim 128), and the numbers are in the README as measured. Trade-off accepted: a weaker retriever, but fully reproducible offline, and it exercises build, search, save and load through the Python API.

## Product quantization: memory first, and it is not faster than the flat index here
`PqIndex` is a plain exhaustive scan over m-byte codes with asymmetric distance computation, written from the 2011 paper. I did not combine it with the graph (IVF or HNSW over codes) or add re-ranking: the point of this item is the codebook and the distance table, and the trade-off they give on their own. One code book per piece, always 256 centroids (one byte), so the only knob is `m`. Cosine normalizes vectors on the way in and then uses the dot table, so a zero vector is rounded to some centroids and sits only *about* at distance 1 (tested with a tolerance, unlike `FlatIndex`). Empty k-means clusters are restarted at a random training point; if all training points are identical the seeding falls back to random picks.

Measured with `tools/measure_pq.cpp` (`./build/measure_pq 20000 64 100` and `... 64 0`; n=20000, dim=64, L2, k=10, 200 queries, one thread, Release build; 4 vCPU Intel Xeon 2.60GHz, g++ 13.3; 2026-12-24; the data is synthetic: 100 Gaussian clusters with spread 0.5, or pure Gaussian; the queries come from the same distribution, so they are *not* close to any stored point, which is the hard case for recall). Flat index: 264 bytes per vector, 249 us/query (clustered), 263 us (Gaussian).

| m | bytes/vector | train s | recall@10 clustered | recall@10 Gaussian | us/query clustered |
|---|---|---|---|---|---|
| 4 | 12 | 3.4 | 0.077 | 0.072 | 119 |
| 8 | 16 | 3.6 | 0.210 | 0.212 | 197 |
| 16 | 24 | 4.6 | 0.526 | 0.507 | 432 |
| 32 | 40 | 8.0 | 0.848 | 0.840 | 1079 |

So the memory shrinks 6.6x to 22x, but recall at 16 bytes is only 0.21 on this data, and with m=32 the scan is *4 times slower* than the flat index (which uses its best kernels; the tool does not print which), because the table lookups are scalar, one query's table is rebuilt every call (m*256 entries), and the results go through a heap. Without re-ranking, PQ alone loses a lot of recall in 64 dimensions of unstructured noise; the usual remedy (rank the top few hundred by code, then re-rank exactly) is not implemented. Not measured: real embeddings, whose structure PQ exploits far better than this noise, other dimensions, larger n.
