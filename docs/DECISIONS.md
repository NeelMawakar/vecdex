# Design decisions

## Build: CMake with FetchContent for Catch2
No vendored test framework and no package manager: one pinned tag (v3.5.2) is fetched at configure time. Trade-off: first configure needs network access.

## Sanitizers as a CMake option
`VECDEX_SANITIZE=address|thread` applies flags to the library and tests together, since mixing instrumented and plain code gives false reports. ASan and TSan cannot be combined, so CI runs them as separate matrix jobs. UBSan is set to abort (`-fno-sanitize-recover`) so a failure fails the test.

## Warnings as errors
`-Wall -Wextra -Wpedantic -Wconversion -Werror` on our own targets only (not Catch2). `-Wconversion` catches silent int/float/size_t narrowing, which matters for index arithmetic.

## Every metric is a distance, smaller is nearer
Inner product is returned as `1 - dot` so that one ordering, one heap and one recall check serve all three metrics. Trade-off: the reported value for inner product is not the raw dot product. L2 is squared, since the square root does not change order and costs time.

## Flat search uses a bounded heap, with deterministic ties
Top-k via a size-k heap is O(n log k) instead of sorting all n. Ties go to the smaller id, so the flat index can serve as an exact oracle: HNSW recall tests compare against a unique answer. Cosine of a zero vector is defined as distance 1 (unrelated) rather than NaN, which would poison comparisons. NaN and infinity are rejected at insert and query, for the same reason.
