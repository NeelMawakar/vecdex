Run on 2026-12-16, Intel(R) Xeon(R) Processor (4 logical CPUs), kernel 6.18.44-fc-v2641, vecdex commit 06e43d7 (kernels: avx2), hnswlib 0.8.0.

Command: `python3 bench/run.py --data clustered`. Data: clustered, n=50000, dim=64, L2, 1000 queries, k=10, M=16, ef_construction=200, one query thread, median of 3 runs.

Build (one thread): vecdex 7.7 s, hnswlib 5.9 s.

| ef | vecdex recall@10 | vecdex QPS | hnswlib recall@10 | hnswlib QPS |
|---|---|---|---|---|
| 10 | 0.6479 | 52778 | 0.6208 | 82333 |
| 20 | 0.8170 | 33239 | 0.7928 | 49673 |
| 40 | 0.9360 | 19519 | 0.9256 | 30058 |
| 80 | 0.9875 | 12044 | 0.9835 | 17334 |
| 160 | 0.9986 | 7163 | 0.9980 | 10237 |
| 320 | 1.0000 | 4227 | 0.9998 | 5979 |

Query threads at ef=80 (`threads=` / `num_threads=`):

| threads | vecdex QPS | hnswlib QPS |
|---|---|---|
| 1 | 12197 | 17345 |
| 2 | 25159 | 31250 |
| 4 | 47539 | 65015 |

vecdex save 0.07 s, load (mmap, checksums, graph copy) 0.05 s, file 18.8 MB; a loaded index returned identical results on 100 queries.
