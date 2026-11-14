# Puzzle T09: Prefix sum

## What you will be able to do

Scan a long array with `tl.cumsum` in three passes: scan each block, scan the block totals, add the totals back.

## See it

A **prefix sum**, also called a **scan**, replaces each number by the sum of all numbers up to and including it.

`tl.cumsum` scans one [[block]]. Other blocks are invisible, so a longer [[prefix sum|scan]] needs three **passes**; a pass is one [[kernel]] launch.

```viz
{"type": "scan-tree", "title": "Three passes scan twelve numbers in three chunks", "mode": "blocks", "values": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], "chunk": 4}
```

Pass 1 scans each chunk and writes its total; pass 2 scans the totals. Pass 3 adds all earlier totals to each chunk. The picture uses chunks of 4; the code uses 1024.

## The idea

Kernel launches on the same stream (the default GPU queue) run in order. That order is the [[barrier]] between passes.

Pass 1 runs one program per [[block]]. It loads `BLOCK_SIZE` values with `other=0.0`; empty [[lane|lanes]] of the last block add 0. It writes the scan to `out` and the block total to `sums[pid]`.

`sums` is an `n_blocks`-element scratch array. The [[mask]] `pid < n_blocks` guards its store: pass 1 passes the real count, pass 2 passes 1.

Pass 2 runs the same kernel with one program over `sums`. It maps `scanned` to the output and `sums` to both input and sums; `n` is the total count, and `n_blocks` is 1. It writes the inclusive scan to `scanned`, not in place, so `sums` stays intact.

Pass 3 reloads `out`, adds `scanned[pid - 1]` to block `pid`, and writes it back. Program 0's load is masked and gives 0.

`n` is at most `BLOCK_SIZE` squared, or the totals stop fitting one block; with 1024 that is 1,048,576.

Measured on the {{kernels.machine.gpu}} over {{kernels.n}} numbers, the three launches took {{kernels.series.all.value * 1000 : 1}} µs. The naive four-launch version took {{blocks.series.naive.value * 1000 : 1}} µs, against {{blocks.series.ref1024.value * 1000 : 1}} µs for the three-pass version.

```viz
{"type": "chart-measured", "title": "The three-pass scan and a four-launch version", "data": "blocks", "series": ["ref1024", "ref2048", "ref4096", "naive"], "relativeTo": "ref1024"}
```

## The code you need

```python compile
@triton.jit
def scan_blocks_kernel(out_ptr, a_ptr, sums_ptr, n, n_blocks, WRITE_SUMS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # 1. the program id, this program's offsets, and the end mask
    # 2. x = load a_ptr + offsets with the mask and other=0.0
    # 3. store tl.cumsum(x, axis=0) at out_ptr + offsets with the mask
    # 4. when WRITE_SUMS is true, store tl.sum(x, axis=0) at sums_ptr + pid, with mask=pid < n_blocks
    pass


@triton.jit
def add_offsets_kernel(out_ptr, scanned_ptr, n, BLOCK_SIZE: tl.constexpr):
    # 5. pid, offsets and mask, as above
    # 6. x = reload out_ptr + offsets with the mask and other=0.0
    # 7. before = tl.load(scanned_ptr + pid - 1, mask=pid > 0, other=0.0)
    # 8. store x + before at out_ptr + offsets with the mask
    pass


def prefix_sum(out, a, n):
    # 9. BLOCK_SIZE = 1024; n_blocks = triton.cdiv(n, BLOCK_SIZE)
    # 10. sums and scanned: torch.empty(n_blocks, device=a.device, dtype=torch.float32)
    # 11. pass 2: scan_blocks_kernel[(1,)](scanned, sums, sums, n_blocks, 1,
    #     WRITE_SUMS=False, BLOCK_SIZE=BLOCK_SIZE)
    pass
```

- `tl.cumsum(x, axis=0)` is inclusive: lane i gets `x[0] + ... + x[i]`.
- `tl.sum(x, axis=0)` is the last value of the scan. Masked lanes load 0, so a partial last block still works.
- `WRITE_SUMS` is a `tl.constexpr` flag. The same kernel runs over data and totals; the branch disappears in the second launch.
- Pass 2 uses a [[grid]] of `(1,)`.
- In pass 3, the [[mask]] `pid > 0` turns off the load for program 0 and gives 0. Scalar loads and stores are allowed with a scalar mask.

## Your task

Write both kernels and `prefix_sum(out, a, n)` for `out[i] = a[0] + ... + a[i]`.

- `a` and `out` hold `n` float32 values. `a` holds numbers from 0 to 3, and `n` is at most 1,048,576.
- The tests use n = 1, 2, 3, 8, 1024, 3000, 100003, 1048576 and 1048573; the last is timed.
- The largest prefix sum is 3,145,728, below 2^24. Float32 stores every integer up to 2^24 exactly.
- All three launches must run Triton [[kernel|kernels]]; pass 2 reuses `scan_blocks_kernel`. No `torch.cumsum`.
- Tests are 50 of the 100 points, the memory check 20 and perf 30. Every load and store needs a mask.
- Torch may only allocate the two scratch arrays with `torch.empty`.
- The memory check does not cover [[out of bounds|out-of-bounds]] reads or small overruns inside the larger chunk the GPU allocator reserved. It also cannot see writes that land beyond a [[guard zone]], skipping over it, or [[race condition|data races]].

## Common mistakes

- **Only the per-block scan.** `tl.cumsum` restarts at every block, so values after block 0 leave out earlier totals. The checker said "out[1024] expected 1531 but got 2".
- **Adding `scanned[pid]` instead of `scanned[pid - 1]`.** Each block adds its own total. The checker said "out[0] expected 3 but got 6".
- **No [[mask]] on the load of `scanned[pid - 1]`.** Program 0 reads memory before `scanned`. The checker refused the code: "(line 28: tl.load has no mask.)" It gave Wrong Answer.

:::details The same thing in CUDA
Puzzle 12 scans one block with Hillis-Steele. [CUDA Puzzle 13](#/puzzles/p13_prefix_sum_blocks) runs that kernel once per block, scans the block totals, then adds the offsets.

```cuda compile
__global__ void add_offsets(float* out, const float* scanned_sums, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x > 0 && i < size) out[i] += scanned_sums[blockIdx.x - 1];
}
```

The CUDA scan keeps its working values in [[shared memory]] and uses two [[barrier|barriers]] per round. `tl.cumsum` does the scan of one block for you, and the end of a kernel is the barrier between blocks.
:::
