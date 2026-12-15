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

## HNSW: heuristic neighbour selection, seeded levels, per-query visited array
Follows Malkov and Yashunin: levels are `floor(-ln U / ln M)`, layer 0 allows `2M` links, upper layers `M`, and links are chosen with the diversity heuristic (Algorithm 4) with keepPrunedConnections. The heuristic costs extra distance computations at build time but matters for clustered data, where "just take the nearest M" links only inside a cluster. Levels come from a seeded `mt19937_64`, so the same seed and insertion order build the same graph (tested). The visited set is a `vector<char>` sized to the index, allocated per query: O(n) memset per search is simple and thread-safe but becomes a cost at millions of points; a reusable epoch-stamped array is the planned fix with the concurrency item. Known limitation: with hundreds of exact duplicates, every new duplicate links to the same earliest nodes (ties break by index), those hubs hit their degree cap, and a search from the entry point reaches only a fraction of the duplicates (observed: 34 of 300). hnswlib behaves similarly; deduplicate first. Inner product is not a true metric, so graph search is less accurate there and its recall bar in tests is lower.
