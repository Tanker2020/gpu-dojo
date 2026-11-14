You are building the assembly stage of a finite-element / graph-analytics pipeline: the entries of a huge sparse matrix are produced **in pieces** (one batch per mesh partition, per time window, per worker), in no particular order, with many contributions to the same position that have to be **added together**. Once the matrix is complete it is frozen into the format the solvers want, **CSR**, and then multiplied by vectors again and again. The matrix is large, so everything lives on the GPU, and each entry must cross PCIe once.

The classic way to assemble such a matrix from coordinate (COO) triplets is sort + segmented reduce + scan. The design question is *when* to do it: after every batch, or once when the matrix is needed.

## API
```cpp
struct SMB;                                    // you define it: the pending entries, the canonical matrix, scratch buffers

SMB* smb_create(int rows, int cols);           // rows, cols >= 1, rows * cols <= 2^40

// Adds n entries (h_rows[i], h_cols[i], h_vals[i]) (0-based, in range). HOST pointers valid only during the call. n may be 0.
// The same (row, col) can occur many times, within a batch and across batches: the values are SUMMED. Values are multiples of 1/2 of
// small magnitude, so float sums are exact in any order and the judge compares results EXACTLY (accumulating in double is fine too).
void smb_add(SMB* m, const int* h_rows, const int* h_cols, const float* h_vals, int n);

// After this call, smb_nnz / smb_spmv / smb_get_csr reflect EVERYTHING added so far. It may be called again after further adds, and
// several times in a row. A position that received at least one entry stays in the matrix even if its sum is 0 (a "structural" zero).
void smb_finalize(SMB* m);

int smb_nnz(SMB* m);                           // number of distinct (row, col) positions that received an entry (as of the last finalize)

// y = A x for the matrix as of the last finalize. h_x: cols floats, h_y: rows floats (HOST). Synchronous.
void smb_spmv(SMB* m, const float* h_x, float* h_y);

// Copies the CSR form of the matrix to the host: h_row_ptr has rows + 1 ints, h_col_idx and h_vals have nnz entries; the columns of a
// row are strictly increasing. Synchronous.
void smb_get_csr(SMB* m, int* h_row_ptr, int* h_col_idx, float* h_vals);

void smb_destroy(SMB* m);                      // frees everything
```
All functions have C++ linkage and are called from one host thread. The judge never calls `smb_nnz`, `smb_spmv` or `smb_get_csr` without a `smb_finalize` after the latest `smb_add`.

## Requirements
### Functional
- After finalize, the matrix is exactly the sum of all added entries: duplicates merged (also across batches and across finalizes), positions sorted by row and then by column, structural zeros kept, `row_ptr` correct for empty rows.
- `smb_spmv` multiplies the frozen matrix; `smb_get_csr` returns it. Both are compared exactly with a host reference.

### Non-functional
- Judge-enforced budget (see the resources card). With `total_entries` = the number of entries ever added, `rows_cols` = `rows + cols`, `in_bytes` = `12` bytes per added entry plus `4 * cols` per `smb_spmv`, `out_bytes` = the bytes of everything read back:
  - host→device traffic at most `in_bytes + 4 KB`: **an entry crosses PCIe once**, however many times you finalize,
  - device→host traffic at most `out_bytes + 16 * calls + 4 KB`,
  - peak device memory at most `96 * total_entries + 24 * (rows + cols) + 4 MB`,
  - at most `12 + 4 * ceil(log2(total_entries + 1))` device allocations (geometric growth: not one allocation per batch),
  - at most `5 * calls + 2 * ceil(log2(total_entries + 1)) + 16` memcpy calls,
  - no device memory left allocated after `smb_destroy`.
- Only CUDA runtime + device code; no external libraries (no thrust/cub, no cuSPARSE). The counters work by intercepting the CUDA runtime memory API (an honor system for learning, not a contest).
- Performance is measured on an assembly run: a 200,000 x 200,000 matrix receives 40 batches of 100,000 entries, then `smb_finalize`, `smb_nnz` and an `smb_spmv`; then 8 more batches, `smb_finalize`, `smb_nnz`, `smb_spmv` and `smb_get_csr`; `smb_create` and `smb_destroy` included.

## Example
```
smb_create(rows = 3, cols = 4)
add(rows = [0,1,0,2,0], cols = [1,0,1,3,2], vals = [2,5,3,-1,4])        (position (0,1) receives 2 and 3)
finalize();  nnz() -> 4
spmv(x = [1,2,3,4])  -> [22, 5, -4]                                     (row 0: 5*2 + 4*3; row 1: 5*1; row 2: -1*4)
get_csr() -> row_ptr = [0,2,3,4], col_idx = [1,2,0,3], vals = [5,4,5,-1]
add(rows = [1,2], cols = [0,0], vals = [-5,7])                          (position (1,0) now sums to 0, and stays)
finalize();  nnz() -> 5
spmv(x = [1,0,0,1])  -> [0, 0, 6]
get_csr() -> row_ptr = [0,2,3,5], col_idx = [1,2,0,0,3], vals = [5,4,0,7,-1]

smb_create(rows = 2, cols = 3)                                          (second example)
finalize();  nnz() -> 0;  spmv(x = [1,2,3]) -> [0,0];  get_csr() -> row_ptr = [0,0,0], col_idx = [], vals = []
add(rows = [1,1], cols = [2,2], vals = [4,-4]);  finalize();  nnz() -> 1;  spmv(x = [1,2,3]) -> [0,0]
get_csr() -> row_ptr = [0,0,1], col_idx = [2], vals = [0]
```

## Constraints
- 1 ≤ rows, cols ≤ 1,000,000 and rows * cols ≤ 2^40
- 0 ≤ n ≤ 8,000,000 per `smb_add`, and at most 8,000,000 entries added in total
- Entry values are multiples of 1/2 with |value| ≤ 1000, and a position never accumulates more than 2^22 in magnitude (so float sums are exact)
