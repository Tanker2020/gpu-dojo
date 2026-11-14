# Puzzle 20: Transpose

## What you will be able to do

Move a matrix in the order that the memory hardware serves best, by staging each tile in shared memory.

## See it

A transpose does no arithmetic. Its speed depends on how the 32 [[lane|lanes]] of a [[warp]] touch memory. [[global memory]] is served in **sectors** of 32 bytes. A warp that reads 32 neighbouring floats (128 bytes) needs 4 sectors. A warp that reads 32 floats far apart needs 32.

```viz
{"type": "memory-access", "title": "The memory accesses of a warp in a transpose", "n": 4096, "kernel": "naive", "controls": ["kernel"]}
```

Step through the three [[kernel|kernels]]. The naive kernel reads a row and writes a column. The [[tile|tiled]] kernels read and write rows, and use [[shared memory]] to turn the tile around.

## The idea

In the naive kernel, lane `x` reads `in[row * cols + col]`, a row of the input, which is [[coalesced]]. It writes `out[col * rows + row]`, and neighbouring lanes are `rows` floats apart. Each lane needs its own sector, so 32 bytes travel for every 4 that are used.

The fix is a **tile**: a [[block]] reads a 32 x 32 piece of `in` into shared memory with neighbouring lanes reading neighbouring floats. After a [[barrier]], the block writes the tile to the transposed place, and neighbouring lanes write neighbouring floats again. Lane `x` now reads `tile[x][y + j]`, a column of the tile.

Shared memory has 32 **banks**, one per word position modulo 32. A bank serves one word per [[clock cycle]]. When two lanes use different words of one bank, that is a **bank conflict**, and the access takes several passes.

In `tile[32][32]` a column has all its words in one bank. With `tile[32][33]` each row starts one bank later, so a column covers all 32 banks.

Nsight Compute counted the real accesses on the {{times.machine.gpu}}. A global store of the naive kernel requested {{profile.rows.naive.store_sectors_per_request : 0}} sectors per instruction, the tiled kernels {{profile.rows.padded.store_sectors_per_request : 0}}. A shared load took {{profile.rows.unpadded.wavefronts_per_shared_load : 0}} passes without padding and {{profile.rows.padded.wavefronts_per_shared_load : 0}} with it.

```viz
{"type": "chart-measured", "title": "Time to transpose the matrix", "data": "times", "relativeTo": "copy"}
```

The naive kernel took {{times.series.naive.value / times.series.padded.value : 1}} times as long as the padded tiled kernel. The tiled kernel took {{times.series.padded.value / times.series.copy.value : 2}} times as long as a plain copy, which is the speed limit.

Padding changed nothing: the two tiled kernels took {{times.series.unpadded.value : 3}} and {{times.series.padded.value : 3}} ms. One warp-wide shared load took {{chains.series.throughput_32.value : 0}} cycles with 8 warps issuing loads, against {{chains.series.throughput_33.value : 1}} with padding. This kernel is limited by global memory, so the extra passes cost no time here.

## The code you need

```cuda compile
__global__ void skeleton(float* out, const float* in, int rows, int cols) {
    __shared__ float tile[TILE][TILE + 1];             // one extra column
    int col = blockIdx.x * TILE + threadIdx.x;
    for (int j = 0; j < TILE; j += BLOCK_ROWS) {        // 4 rows per thread
        int row = blockIdx.y * TILE + threadIdx.y + j;
        // 1. if inside `in`: tile[threadIdx.y + j][threadIdx.x] = in[row * cols + col]
    }
    __syncthreads();                                    // outside every if
    // 2. the block indices swap: the output tile starts at row blockIdx.x * TILE, column blockIdx.y * TILE
    //    out_col = blockIdx.y * TILE + threadIdx.x; out_row = blockIdx.x * TILE + threadIdx.y + j
    //    read tile[threadIdx.x][threadIdx.y + j]; guard: out_row < cols && out_col < rows
    //    out[out_row * rows + out_col]
}
```

The block has 32 x 8 [[thread|threads]] for a 32 x 32 tile, so each thread handles the rows `threadIdx.y`, `+ 8`, `+ 16` and `+ 24`.

## Your task

Implement `transpose(float* out, const float* in, int rows, int cols)`. `in` has `rows` x `cols` floats and `out` has `cols` x `rows`, both row-major: `out[c * rows + r] = in[r * cols + c]`.

- The harness defines `TILE` as 32 and `BLOCK_ROWS` as 8. The block is `(32, 8)` and the [[grid]] is `(ceil(cols / 32), ceil(rows / 32))`.
- Your source must use `__shared__`. Every input element is different, so a misplaced element shows.
- Tests: 5 x 7 (20 points), 33 x 65 (30), 170 x 130 (15), 1000 x 777 (15) and 4096 x 4096 (20; also timed). None is square except the last.
- [[compute-sanitizer]] runs the memory, [[race condition|race]] and barrier checks. The two largest tests are skipped under the sanitizer.
- Gold is within 15 percent of the reference time. The unpadded tile earned gold too.

## Common mistakes

- **Block indices not swapped.** The 5 x 7 test has one block and passes. The others fail: "out[0][32] expected 2081 but got 33".
- **No [[barrier]] between filling the tile and reading it.** Even 5 x 7 fails, and the [[race condition|race]] check reports a "Potential RAW hazard".
- **A bank conflict that no check reports.** The unpadded tile passed every test and every sanitizer check, at the same speed. Only a profiler counts the passes.

:::details Going deeper
To count bank conflicts in your own kernel, divide the Nsight Compute counter `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld` by `sm__sass_inst_executed_op_shared_ld`. A value near 1 means no conflicts.

A chain of dependent column loads, where each load waits for the one before, took {{chains.series.latency_32.value : 0}} cycles per load without padding and {{chains.series.latency_33.value : 0}} with it: {{chains.series.latency_32.value / chains.series.latency_33.value : 1}} times as long, not 32 times.
:::
