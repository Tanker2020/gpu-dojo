## Overview
Building a sparse matrix from unordered contributions is a sorting problem in disguise: after the entries are sorted by `(row, col)`, duplicates are neighbours, a segmented sum merges them, and the row pointers fall out of a binary search. The design question is **when to pay for that**. A builder that restores the canonical form after every batch pays `O(total)` for each of them. A builder that only appends and does all the work in `finalize` pays `O(total)` once per *use* of the matrix.

## Clarifying the requirements
- *Access pattern:* many `smb_add` calls (in the benchmark, 48 batches of 100,000 entries), few `smb_finalize` calls (2), several `smb_spmv` (2) and one full read-back. Batches arrive unsorted, positions repeat inside a batch and across batches.
- *What dominates cost?* Moving and ordering 4.8 million 12-byte entries. The PCIe transfer of 59 MB takes 3.3 ms; a radix sort of 4.8 million (key, value) pairs reads and writes 12 bytes per entry per pass, 5 passes for 36-bit keys; the segmented reduce and the row pointers are one pass each.
- *Which limits bind?* `h2d <= entries + x vectors`: an entry crosses PCIe once, so a host-side mirror that is re-sent at every finalize is rejected. `d2h <= results`: the sort cannot happen on the host. `allocations <= 12 + 4 log2(total)`: every buffer grows geometrically; 120 tiny batches must not cause 120 reallocations. `peak <= 96 B x entries`: the pending buffer, its ping-pong twin and the temporaries all fit, but not a dense matrix and not `n` copies.
- *Semantics the tests pin down:* duplicates are summed within and across batches and across finalizes; a position whose sum is 0 **stays in the structure** (`nnz` and the CSR show it); rows may be empty (`row_ptr` repeats); the first and last cell, 1 x N, N x 1 and 1 x 1 matrices; columns strictly increasing within a row; keys of up to 36 bits (a 50,000 x 700,000 matrix) need more than the 32 bits a lazy sort would cover; finalize can be repeated or called with nothing new.

## Design 1: canonical after every add
```include cuda/naive.cu
```
Every `smb_add` appends its batch to the canonical matrix and immediately runs the full pipeline (radix sort of *everything*, flag + scan + segmented sum, row pointers). The code is the same as Design 2 apart from one line: `smb_finalize(s)` at the end of `smb_add`. After every add the matrix is valid and `smb_finalize` is a no-op, which is a legitimate API reading, and it is within every limit. But 48 adds mean 48 sorts of a growing array.

## Design 2: append now, sort once at finalize
```include cuda/solution.cu
```
- **Pending entries:** `smb_add` uploads the three arrays (into the idle second buffer, used as staging), and one kernel writes `key = row * cols + col` and the value to the end of buffer `A`. No sorting, no dedup: `O(batch)`.
- **Radix sort:** LSD, **8 bits per pass**, as many passes as the keys have bits (`ceil(kbits / 8)`: 1 pass for a 3 x 4 matrix, 5 for 200,000 x 200,000). A stable pass needs the destination of every element: the histogram kernel writes per-block digit counts in **digit-major** order (`H[digit * nblocks + block]`), an exclusive scan of `H` gives each (digit, block) pair its global offset, and the scatter kernel ranks elements inside the block. For that rank it uses `__match_any_sync` (the number of lower lanes of the warp with the same digit), plus a per-warp table of digit counts scanned over the 32 warps *in order*, which is what makes the pass stable.
- **Scan:** `k_scan_local` (4 elements per thread, a warp-shuffle block scan), `k_scan_sums` (one block scans the per-block totals), `k_scan_add`: a three-kernel exclusive scan used for the histogram and the flags.
- **Segmented reduce:** `k_flags` marks the first element of each run of equal keys, an exclusive scan numbers the runs, `k_starts` records where each run begins, and `k_reduce` gives each run to one thread that sums it in double. The unique sorted keys and sums are written into the buffer that was *not* holding the sorted data, which becomes the new `A`.
- **CSR:** `row_ptr[r]` = a binary search for `r * cols` in the sorted keys; no `col_idx` array is stored, because the column of entry `e` in row `r` is `keys[e] - r * cols`, which `smb_spmv` (a warp per row) uses directly and `smb_get_csr` materialises with one `key % cols` kernel.
- **Memory:** two buffers `A`, `B` of `cap` entries (8-byte key + 4-byte value) and one block of temporaries `T` (flags, positions, run starts, histogram, scan sums). Capacity doubles on demand, copying old entries device-to-device: 3 allocations per growth.

## Resource & performance analysis
```perf-table
```
Measured on the benchmark (4.8 million entries): Design 2 takes about **24 ms**, Design 1 about **92 ms** (3.8x slower). Profile of Design 2: the two finalizes sort 4.0 and 4.8 million entries; one scatter pass takes **0.36 ms** (4.8 million entries, 12 B read and 12 B written each: about 320 GB/s), the histograms 0.07 ms, the reduce 0.22 ms, the spmv 0.1 ms, so a finalize is about 3 ms of GPU time; the rest is PCIe (59 MB up, 41 MB down for the CSR read-back, 75 MB of device-to-device copies from buffer growth). Design 1 does 48 sorts of arrays that grow from 100,000 to 4.8 million entries. The ratio depends on how many adds happen between uses: with 2 adds per finalize both designs would be close, with hundreds of tiny adds per finalize Design 1 would be hundreds of times slower. Resources are the same for both: 366 MB peak (76 bytes per entry), 24 allocations, 0 leaked.

## Trade-offs and alternatives
- **Merge instead of re-sort.** The canonical matrix is already sorted, so a finalize only needs to sort the *new* entries and merge two sorted lists (merge path). That makes a finalize `O(new log new + total)` instead of `O(total x passes)`, and it is how incremental builders work.
- **Sorting key size.** Radix passes are linear in the key bits: remapping rows through a dense rank, or sorting by row first with a counting sort and by column inside rows, can save passes.
- **Hash-based accumulation** (an open-addressing table keyed by position, as in problem 111) merges duplicates without sorting, but sorted output is needed for CSR anyway.
- **Segmented reduce by one thread per run** is slow when one position receives millions of entries (the "hot entry" test); a block-per-long-run path or a segmented scan balances it. A float-valued matrix needs a *deterministic* order of summation if results must be reproducible: the sort is stable here, and the run is summed in input order.
- **Formats.** CSR is right for SpMV; ELL/SELL-C-sigma or blocked formats are faster on GPUs for regular rows, COO for scatter-heavy kernels.

## Common mistakes
- Not summing duplicates (last write wins) or summing only within a batch: **Wrong Answer** from the first example.
- Dropping the positions whose sum is 0 (reporting only nonzero values): **Wrong Answer** (`smb_nnz() = 4, expected 5`).
- An unstable radix pass, or too few passes for the key width (`kbits = 32` for a 36-bit key): **Wrong Answer** or **Runtime Error** (unsorted keys break the run detection and the binary search).
- `upper_bound` instead of `lower_bound` for `row_ptr`: **Wrong Answer**.
- Using `key % rows` instead of `key - row * cols` for the column: **Wrong Answer** on a non-square matrix.
- Re-sending the accumulated host entries at every finalize, or downloading to sort on the host: **Resource Limit Exceeded** (`h2d_bytes` / `d2h_bytes`).
- Reallocating the buffers to the exact size on every add: **Resource Limit Exceeded** (`allocations = 363, but at most 56`).
- Forgetting a buffer in `smb_destroy`: **Memory Leak**.

## Going further
Read the CUB radix sort paper ("Onesweep"), the merge-path algorithm, and how cuSPARSE, Kokkos Kernels and PETSc assemble matrices from COO. For finite-element assembly, look at graph colouring to avoid atomics when scattering element matrices.
