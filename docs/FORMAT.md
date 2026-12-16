# File format, versions 1 and 2

All integers are little-endian (the build refuses to compile on a big-endian host). One file holds one index.

| Offset | Type | Field |
|---|---|---|
| 0 | 8 bytes | magic `VECDEXIX` |
| 8 | u32 | format version (1, or 2 when entries are deleted) |
| 12 | u32 | kind: 1 flat, 2 HNSW |
| 16 | u32 | metric: 0 L2, 1 inner product, 2 cosine |
| 20 | u32 | dimension |
| 24 | u64 | vector count |
| 32 / 36 / 40 | u32 / u32 / u64 | HNSW `m`, `ef_construction`, `seed` (0 for flat) |
| 48 / 52 | i32 / u32 | HNSW top level (-1 when empty), entry node |
| 56 .. 119 | 8 × u64 | offset and length of the ids, vectors, links and random-state sections |
| 120 | u32 | CRC-32 of every byte from 192 to the end of the file |
| 128 | u64 | total file size |
| 136 | u32 | CRC-32 of the 192-byte header with this field set to zero |
| 144 / 152 | u64 / u64 | offset and length of the deleted-entries section (both 0 when there is none, always so in version 1) |
| 192 | | payload |

Payload sections, in order: **ids** (`count` × u64); zero padding to a 64-byte boundary; **vectors** (`count × dim` × f32, row-major, 64-byte aligned so a mapping can be used directly); **links** (HNSW only: for each node, a u32 level count, then for each level a u32 degree and that many u32 neighbours); **random state** (HNSW only: the text form of the `std::mt19937_64` state, so that inserts after a load continue the same level sequence); **deleted entries** (version 2 only: ceil(count/8) bytes, bit `i % 8` of byte `i / 8` set when node `i` is a tombstone; padding bits must be zero). A flat index never has deleted entries: its `remove` deletes for real.

The section offsets and lengths are redundant with `count` and `dim`; a reader recomputes them and rejects any mismatch, and checks every length against the file size before allocating.

## What a reader checks

1. Magic, version, kind, metric, dimension; file size equals the size in the header (catches truncation and trailing bytes).
2. Both checksums. A CRC-32 detects every change confined to 32 bits, so any single-byte change fails one of them (tested on a small HNSW file: every byte position, three XOR masks).
3. Structure, which matters because a checksum cannot stop a file that was *written* wrong or edited with its checksum recomputed: ids of live nodes unique (a deleted id may have been added again); vectors finite and at most 1e15 in magnitude; every level count in 1..64; every degree within the bound for its level (`2m` on layer 0, `m` above); every link in range, not a self-link, and pointing at a node that exists on that layer; the entry point is on the top level and the top level matches the graph; the random-state text has exactly 313 numbers and a position of at most 312.

Any failure throws `FormatError`. No part of a failed load is kept.

## Compatibility

A reader accepts versions 1 and 2 and rejects any other rather than guessing. A writer emits version 1 unless something is deleted, so files without deletions are readable by older builds. Version 2 adds one section; a version 1 file must have no deleted section, and a version 2 file must have exactly ceil(count/8) bytes of it. The random state is the text form written by this standard library; a file written with one standard library may not be accepted by another (it is rejected with "random state is not understood", never misread). Files are not portable to big-endian machines.
