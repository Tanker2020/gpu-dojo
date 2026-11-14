## Overview
Searching is embarrassingly parallel over **start positions**: each position can be tested independently. The out-of-core aspect adds one correctness issue and one performance issue. Correctness: matches that cross a chunk boundary. Performance: the kernel is much cheaper than moving the bytes, so the program is limited by PCIe unless transfers and compute overlap.

## Clarifying the requirements
- *Seams:* a chunk that *owns* start positions `[a, b)` needs the bytes `[a, b + m - 1)`. If every start position belongs to exactly one chunk and each chunk uploads its own `m - 1` halo bytes, nothing is missed and nothing is counted twice. Uploading overlaps by `m - 1` bytes per chunk (at most 63 per 32 MB) is negligible against the `1.05 ×` limit.
- *What dominates cost?* 512 MiB at the measured **24.0 GB/s pinned H2D** = **22.4 ms**. The kernel is as many positions as bytes with an early-exit compare against a cached 32-byte pattern; the benchmark text is 90% `a` and the pattern starts with 31 `a`, so on average roughly ten byte comparisons per position are needed.
- *Which limits bind?* The 128 MB device budget (the text is 4x bigger) and `h2d ≤ 1.05 n`.

## Design 1: Sequential chunks
```include cuda/naive.cu
```
One 32 MB buffer: upload a chunk, run the search, wait, upload the next. Correct, within every limit, 33.7 ms. The copy engine and the SMs take turns instead of working together.

## Design 2: Chunks with halo on three streams
```include cuda/solution.cu
```
- **Ownership:** chunk `c` owns start positions `[c * CHUNK, (c + 1) * CHUNK)`, clipped to `n - m + 1`. It uploads `npos + m - 1` bytes, so the last owned position can read the whole pattern's worth of text.
- **Kernel:** grid-stride loop over owned positions; each thread compares until the first mismatch, accumulates a local count, a warp shuffle reduces it, and one `atomicAdd` per warp updates a `unsigned long long` counter that stays on the device for the whole run. The pattern travels in the kernel arguments (a 68-byte struct), so there is no pattern buffer to allocate.
- **Overlap:** three streams, each with its own 32 MB buffer: while one chunk is searched the next is uploading.
- Only 8 bytes (the total) come back.

## Resource & performance analysis
```perf-table
```
Design 2 takes **25.4 ms**, about 21 GB/s: 94% of the 22.4 ms transfer lower bound at 24.0 GB/s. Design 1 takes **33.7 ms**, which is the upload plus the (hidden in Design 2) kernel time, about 11 ms. Device memory: 96 MB (three chunk buffers) for Design 2, 32 MB for Design 1, both under the 128 MB budget.

## Trade-offs and alternatives
- **Smarter matching:** on a GPU the per-position approach is standard because it needs no shared state. For long patterns, comparing the *last* byte first, or using a hash of the first 4-8 bytes as a pre-filter, cuts the average number of compares (the benchmark text is deliberately a bad case for the front-to-back compare).
- **Streaming vs a larger chunk:** a bigger chunk means fewer launches and copies but a longer pipeline fill/drain; with 16 chunks it hardly matters.
- **Dedup by position** is the alternative to the halo trick: let each chunk overlap by `m - 1` and count only matches that *start* in its own region. It is the same idea expressed differently; counting every match found in a halo-extended chunk without a start-ownership rule counts boundary matches twice.

## Common mistakes
- No halo (each chunk is `[a, b)` only): matches crossing a boundary are lost: **Wrong Answer** with a message about matches lost at a chunk boundary.
- A halo plus no ownership rule (for example, counting all matches in `[a, b + m - 1)` for every chunk): matches in the overlap are counted twice: **Wrong Answer**.
- Off-by-one on the last chunk (`n - m + 1` start positions, not `n`): reading past the end of the chunk buffer is a **Memory Error** even when the count is right (a start position `s > n - m` can match only if bytes beyond the text are read).
- Resetting the device counter for each chunk: **Wrong Answer** (only the last chunk counts). Forgetting to initialize it at all: **Wrong Answer** with garbage counts.
- Treating overlapping matches as non-overlapping (skipping `m` positions after a hit): **Wrong Answer** on Example 2.
- Not freeing the chunk buffers or the counter: **Memory Leak**.

## Going further
Real grep engines use skip tables (Boyer-Moore-Horspool) or SIMD prefilters on the CPU; GPU string matching systems (Aho-Corasick for many patterns) put the automaton in shared or constant memory. The chunk/halo pattern is identical for any "windowed" operation: convolution, n-gram counting, stencils over large arrays.
