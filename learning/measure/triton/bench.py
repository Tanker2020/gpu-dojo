#!/usr/bin/env python3
"""One measurement run for the Triton lessons T01-T12. Run by learning/measure/measure_triton.py with the Triton environment's python.

  python bench.py first_launch|blocks|arith|mask|overrun|map2d|broadcast|scale_shift|rowsum|pooling|prefix|prefix_passes|tile_dot|matmul|knobs|autotune_first
  prints one JSON object

Timing method: the GPU is first kept busy for 0.3 s (it idles at a low clock); each sample times enough back-to-back launches to last at least
5 ms (CUDA events, torch.cuda.synchronize around them); the value is the median of 15 samples. Compile time is never inside a timed region
(the first launch happens before the warm-up), except in `first_launch` and `autotune_first`, which measure exactly that."""
import json
import math
import statistics
import sys
import time

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def zip_kernel(out_ptr, a_ptr, b_ptr, FMAS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    v = tl.load(a_ptr + offsets) + tl.load(b_ptr + offsets)
    for _ in range(FMAS):
        v = v * 1.0001 + 0.5
    tl.store(out_ptr + offsets, v)


@triton.jit
def ten_kernel(out_ptr, a_ptr, n, MASKED: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if MASKED:
        mask = offsets < n
        tl.store(out_ptr + offsets, tl.load(a_ptr + offsets, mask=mask) + 10.0, mask=mask)
    else:
        tl.store(out_ptr + offsets, tl.load(a_ptr + offsets) + 10.0)


@triton.jit
def map2d_kernel(out_ptr, a_ptr, n_rows, n_cols, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr):
    cols = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
    rows = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)
    mask = (rows[:, None] < n_rows) & (cols[None, :] < n_cols)
    offs = rows[:, None] * n_cols + cols[None, :]
    x = tl.load(a_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + 10.0, mask=mask)


@triton.jit
def broadcast_kernel(out_ptr, a_ptr, b_ptr, n_rows, n_cols, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr):
    cols = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
    rows = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)
    cmask = cols < n_cols
    rmask = rows < n_rows
    row = tl.load(a_ptr + cols, mask=cmask)
    column = tl.load(b_ptr + rows, mask=rmask)
    offs = rows[:, None] * n_cols + cols[None, :]
    mask = rmask[:, None] & cmask[None, :]
    tl.store(out_ptr + offs, column[:, None] + row[None, :], mask=mask)


@triton.jit
def scale_shift_kernel(out_ptr, a_ptr, n, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    tl.store(out_ptr + offsets, tl.load(a_ptr + offsets, mask=mask) * 2.5 - 1.0, mask=mask)


def timeit(launch, samples=15, min_ms=5.0, warm_s=0.3):
    t0, k = time.perf_counter(), 0
    while time.perf_counter() - t0 < warm_s or k < 5:
        launch()
        k += 1
        if k % 64 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(3):
        launch()
    b.record()
    b.synchronize()
    per = max(a.elapsed_time(b) / 3, 1e-4)
    reps = int(min(max(math.ceil(min_ms / per), 1), 400))
    ts = []
    for _ in range(samples):
        a.record()
        for _ in range(reps):
            launch()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) / reps)
    return statistics.median(ts)


def first_launch():
    n = 4096
    a, out = torch.arange(n, device="cuda", dtype=torch.float32), torch.empty(n, device="cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    handle = ten_kernel[(n // 256,)](out, a, n, MASKED=True, BLOCK_SIZE=256)
    torch.cuda.synchronize()
    first = (time.perf_counter() - t0) * 1000
    num_warps = int(handle.metadata.num_warps)
    t0 = time.perf_counter()
    for _ in range(100):
        ten_kernel[(n // 256,)](out, a, n, MASKED=True, BLOCK_SIZE=256)
    torch.cuda.synchronize()
    later = (time.perf_counter() - t0) * 1000 / 100
    return {"first_ms": first, "later_ms": later, "default_num_warps": num_warps, "default_threads": num_warps * 32}


def blocks():
    n = 1 << 25
    a, b, out = torch.randn(n, device="cuda"), torch.randn(n, device="cuda"), torch.empty(n, device="cuda")
    res = {}
    for bs in (1, 4, 16, 64, 256, 1024):
        f = lambda: zip_kernel[(n // bs,)](out, a, b, FMAS=0, BLOCK_SIZE=bs)
        f()
        torch.cuda.synchronize()
        res[f"b{bs}"] = timeit(f)
    return {"n": n, **res}


def arith():
    n = 1 << 25
    a, b, out = torch.randn(n, device="cuda"), torch.randn(n, device="cuda"), torch.empty(n, device="cuda")
    res = {}
    for fm in (0, 16, 64, 256, 1024):
        f = lambda: zip_kernel[(n // 1024,)](out, a, b, FMAS=fm, BLOCK_SIZE=1024)
        f()
        torch.cuda.synchronize()
        res[f"f{fm}"] = timeit(f)
    return {"n": n, **res}


def mask():
    n = 1 << 25
    a, out = torch.randn(n, device="cuda"), torch.empty(n, device="cuda")
    res = {}
    for name, m in (("masked", True), ("unmasked", False)):
        f = lambda: ten_kernel[(n // 1024,)](out, a, n, MASKED=m, BLOCK_SIZE=1024)
        f()
        torch.cuda.synchronize()
        res[name] = timeit(f)
    return {"n": n, **res}


def map2d():
    """T04: the 2D map on a matrix whose sides are not multiples of any of the block shapes."""
    rows, cols = 4097, 8191
    a, out = torch.randn((rows, cols), device="cuda"), torch.empty((rows, cols), device="cuda")
    res = {}
    for bx, by in ((8, 2), (8, 4), (16, 2), (16, 4), (16, 8), (32, 4), (64, 4), (128, 4)):
        f = lambda bx=bx, by=by: map2d_kernel[(triton.cdiv(cols, bx), triton.cdiv(rows, by))](
            out, a, rows, cols, BLOCK_X=bx, BLOCK_Y=by)
        f()
        torch.cuda.synchronize()
        res[f"x{bx}y{by}"] = timeit(f)
    return {"rows": rows, "cols": cols, **res}


def broadcast():
    """T05: the broadcast kernel at several shapes, and the 2D map that reads a full matrix of the same output size."""
    rows, cols = 4097, 8191
    a, b = torch.rand(cols, device="cuda"), torch.rand(rows, device="cuda")
    full, out = torch.randn((rows, cols), device="cuda"), torch.empty((rows, cols), device="cuda")
    res = {}
    for bx, by in ((8, 8), (16, 4), (16, 8), (32, 4), (32, 8), (64, 4), (64, 8), (128, 4)):
        f = lambda bx=bx, by=by: broadcast_kernel[(triton.cdiv(cols, bx), triton.cdiv(rows, by))](
            out, a, b, rows, cols, BLOCK_X=bx, BLOCK_Y=by)
        f()
        torch.cuda.synchronize()
        res[f"x{bx}y{by}"] = timeit(f)
    flat = lambda: map2d_kernel[(triton.cdiv(cols, 64), triton.cdiv(rows, 8))](out, full, rows, cols, BLOCK_X=64, BLOCK_Y=8)
    flat()
    torch.cuda.synchronize()
    res["flat"] = timeit(flat)
    return {"rows": rows, "cols": cols, **res}


def scale_shift():
    """T06: the block-size curve of the masked scale-and-shift kernel, with the warps Triton chose for each size."""
    n = (1 << 25) + 5
    a, out = torch.randn(n, device="cuda"), torch.empty(n, device="cuda")
    res, warps = {}, {}
    for bs in (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536):
        f = lambda bs=bs: scale_shift_kernel[(triton.cdiv(n, bs),)](out, a, n, BLOCK_SIZE=bs)
        handle = f()
        torch.cuda.synchronize()
        res[f"b{bs}"] = timeit(f)
        nw = int(handle.metadata.num_warps)
        warps[f"b{bs}"] = {"num_warps": nw, "threads": nw * 32, "per_thread": round(bs / (nw * 32), 3),
                           "n_regs": int(getattr(handle, "n_regs", 0)), "n_spills": int(getattr(handle, "n_spills", 0))}
    return {"n": n, "warps": warps, **res}


@triton.jit
def rowsum_full_kernel(out_ptr, a_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(a_ptr + row * n_cols + cols, mask=mask, other=0.0)
    tl.store(out_ptr + row, tl.sum(x, axis=0), mask=row < n_rows)


@triton.jit
def rowsum_loop_kernel(out_ptr, a_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    base = row * n_cols
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(0, n_cols, BLOCK_SIZE):
        offsets = start + cols
        mask = offsets < n_cols
        acc += tl.load(a_ptr + base + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + row, tl.sum(acc, axis=0), mask=row < n_rows)


@triton.jit
def pool3_kernel(out_ptr, a_ptr, n, BLOCK_SIZE: tl.constexpr):
    i = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = i < n
    mid = tl.load(a_ptr + i, mask=mask, other=0.0)
    left1 = tl.load(a_ptr + i - 1, mask=mask & (i >= 1), other=0.0)
    left2 = tl.load(a_ptr + i - 2, mask=mask & (i >= 2), other=0.0)
    tl.store(out_ptr + i, mid + left1 + left2, mask=mask)


@triton.jit
def scan_blocks_kernel(out_ptr, a_ptr, sums_ptr, n, n_blocks, WRITE_SUMS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = tl.load(a_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, tl.cumsum(x, axis=0), mask=mask)
    if WRITE_SUMS:
        tl.store(sums_ptr + pid, tl.sum(x, axis=0), mask=pid < n_blocks)


@triton.jit
def copy_totals_kernel(sums_ptr, out_ptr, n_blocks, BLOCK_SIZE: tl.constexpr):
    idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < n_blocks
    last = tl.load(out_ptr + (idx + 1) * BLOCK_SIZE - 1, mask=mask, other=0.0)
    tl.store(sums_ptr + idx, last, mask=mask)


@triton.jit
def add_offsets_kernel(out_ptr, sums_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = tl.load(out_ptr + offsets, mask=mask, other=0.0)
    before = tl.load(sums_ptr + pid - 1, mask=pid > 0, other=0.0)
    tl.store(out_ptr + offsets, x + before, mask=mask)


def rowsum():
    """T07: one program per row, either one full-row block or a block-stride loop of a given width."""
    rows, cols = 4097, 4093
    a, out = torch.randn((rows, cols), device="cuda"), torch.empty(rows, device="cuda")
    res = {}
    for bs in (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
        f = lambda bs=bs: rowsum_loop_kernel[(rows,)](out, a, rows, cols, BLOCK_SIZE=bs)
        f()
        torch.cuda.synchronize()
        res[f"loop{bs}"] = timeit(f)
    for bs in (4096, 8192):
        f = lambda bs=bs: rowsum_full_kernel[(rows,)](out, a, rows, cols, BLOCK_SIZE=bs)
        f()
        torch.cuda.synchronize()
        res[f"full{bs}"] = timeit(f)
    return {"rows": rows, "cols": cols, **res}


def pooling():
    """T08: the three-load sliding-window sum at several block sizes."""
    n = (1 << 25) + 5
    a, out = torch.randn(n, device="cuda"), torch.empty(n, device="cuda")
    res = {}
    for bs in (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536):
        f = lambda bs=bs: pool3_kernel[(triton.cdiv(n, bs),)](out, a, n, BLOCK_SIZE=bs)
        f()
        torch.cuda.synchronize()
        res[f"b{bs}"] = timeit(f)
    return {"n": n, **res}


def _prefix(out, a, n, block, naive=False):
    nb = triton.cdiv(n, block)
    sums = torch.empty(nb, device=a.device, dtype=torch.float32)
    scanned = torch.empty(nb, device=a.device, dtype=torch.float32)
    if naive:
        scan_blocks_kernel[(nb,)](out, a, sums, n, nb, WRITE_SUMS=False, BLOCK_SIZE=block)
        copy_totals_kernel[(triton.cdiv(nb, block),)](sums, out, nb, BLOCK_SIZE=block)
    else:
        scan_blocks_kernel[(nb,)](out, a, sums, n, nb, WRITE_SUMS=True, BLOCK_SIZE=block)
    scan_blocks_kernel[(1,)](scanned, sums, sums, nb, nb, WRITE_SUMS=False, BLOCK_SIZE=block)
    add_offsets_kernel[(nb,)](out, scanned, n, BLOCK_SIZE=block)


def prefix():
    """T09: the complete three-pass scan at several block sizes, and the four-launch naive version."""
    n = (1 << 20) - 3
    a, out = torch.randn(n, device="cuda"), torch.empty(n, device="cuda")
    res = {}
    for block in (1024, 2048, 4096):
        f = lambda block=block: _prefix(out, a, n, block)
        f()
        torch.cuda.synchronize()
        res[f"ref{block}"] = timeit(f)
    f = lambda: _prefix(out, a, n, 1024, naive=True)
    f()
    torch.cuda.synchronize()
    res["naive"] = timeit(f)
    return {"n": n, **res}


def prefix_passes():
    """T09: each launch of the three-pass scan, timed apart, at BLOCK_SIZE 1024."""
    n = (1 << 20) - 3
    a, out = torch.randn(n, device="cuda"), torch.empty(n, device="cuda")
    block = 1024
    nb = triton.cdiv(n, block)
    sums = torch.empty(nb, device="cuda", dtype=torch.float32)
    scanned = torch.empty(nb, device="cuda", dtype=torch.float32)

    def k1():
        scan_blocks_kernel[(nb,)](out, a, sums, n, nb, WRITE_SUMS=True, BLOCK_SIZE=block)

    def k2():
        scan_blocks_kernel[(1,)](scanned, sums, sums, nb, nb, WRITE_SUMS=False, BLOCK_SIZE=block)

    def k3():
        add_offsets_kernel[(nb,)](out, scanned, n, BLOCK_SIZE=block)

    def all_three():
        k1()
        k2()
        k3()

    res = {}
    for name, f in (("k1", k1), ("k2", k2), ("k3", k3), ("all", all_three)):
        f()
        torch.cuda.synchronize()
        res[name] = timeit(f)
    return {"n": n, **res}


# ----------------------------------------------------------------------------
# T10: one program multiplies a whole small tile
# ----------------------------------------------------------------------------
T10_CASES = [(16, 16, 16), (32, 16, 64), (64, 32, 16), (20, 24, 17), (1, 32, 16), (32, 1, 16), (64, 64, 64)]


def _t10_case(M, N, K):
    """The exact inputs of puzzles_triton/t10_tile_dot/test.py (same seeds)."""
    a = np.random.default_rng(11 * M + 3 * K + 7).uniform(-1.0, 1.0, M * K).astype(np.float32).reshape(M, K)
    b = np.random.default_rng(13 * N + 5 * K + 11).uniform(-1.0, 1.0, K * N).astype(np.float32).reshape(K, N)
    return a, b


@triton.jit
def tile_dot_kernel(out_ptr, a_ptr, b_ptr, M, N, K, MODE: tl.constexpr,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    a = tl.load(a_ptr + rows[:, None] * K + ks[None, :], mask=(rows[:, None] < M) & (ks[None, :] < K), other=0.0)
    b = tl.load(b_ptr + ks[:, None] * N + cols[None, :], mask=(ks[:, None] < K) & (cols[None, :] < N), other=0.0)
    if MODE == 0:
        acc = tl.dot(a, b)                                   # the default for float32: TF32
    elif MODE == 1:
        acc = tl.dot(a, b, input_precision="ieee")
    else:
        acc = tl.sum(a[:, :, None] * b[None, :, :], axis=1)  # the explicit broadcast and sum
    tl.store(out_ptr + rows[:, None] * N + cols[None, :], acc, mask=(rows[:, None] < M) & (cols[None, :] < N))


def tile_dot():
    """T10: the largest error of the default (TF32) and ieee tl.dot on the seven test shapes, and the three times at 64 x 64 x 64."""
    res = {}
    for (M, N, K) in T10_CASES:
        a, b = _t10_case(M, N, K)
        expected = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)
        ta, tb = torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda()
        out = torch.empty((M, N), device="cuda")
        bm, bn, bk = triton.next_power_of_2(M), triton.next_power_of_2(N), triton.next_power_of_2(K)
        for mode, name in ((0, "tf32"), (1, "ieee")):
            tile_dot_kernel[(1,)](out, ta, tb, M, N, K, MODE=mode, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk)
            torch.cuda.synchronize()
            res[f"{name}_{M}_{N}_{K}"] = float(np.abs(out.cpu().numpy() - expected).max())
    M = N = K = 64
    a, b = _t10_case(M, N, K)
    ta, tb = torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda()
    out = torch.empty((M, N), device="cuda")
    for mode, name in ((0, "tf32"), (1, "ieee"), (2, "sum")):
        f = lambda mode=mode: tile_dot_kernel[(1,)](out, ta, tb, M, N, K, MODE=mode, BLOCK_M=M, BLOCK_N=N, BLOCK_K=K)
        f()
        torch.cuda.synchronize()
        res[f"ms_{name}"] = timeit(f)
    return res


# ----------------------------------------------------------------------------
# T11: tiled matmul, against torch with TF32 off
# ----------------------------------------------------------------------------
T11_CASES = [(1, 1, 1), (3, 5, 7), (1, 129, 65), (129, 1, 65), (100, 70, 50), (64, 64, 33), (300, 500, 65),
             (48, 40, 24), (40, 30, 24), (1024, 1024, 1024)]


def _t11_case(M, N, K):
    """The exact inputs of puzzles_triton/t11_matmul/test.py and t12_knobs/test.py (same seeds)."""
    a = np.random.default_rng(1000 + 3 * M + K).uniform(-1.0, 1.0, M * K).astype(np.float32).reshape(M, K)
    b = np.random.default_rng(2000 + 5 * N + K).uniform(-1.0, 1.0, K * N).astype(np.float32).reshape(K, N)
    return a, b


@triton.jit
def mm_kernel(c_ptr, a_ptr, b_ptr, M, N, K,
              stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
              MODE: tl.constexpr, BS_M: tl.constexpr, BS_N: tl.constexpr, BS_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BS_M + tl.arange(0, BS_M)
    rn = pid_n * BS_N + tl.arange(0, BS_N)
    rk = tl.arange(0, BS_K)
    acc = tl.zeros((BS_M, BS_N), dtype=tl.float32)
    steps = tl.cdiv(K, BS_K)
    if MODE == 4:
        steps = steps - 1                    # the "missing the last K step" mistake
    for k in range(0, steps):
        kk = k * BS_K + rk
        a = tl.load(a_ptr + rm[:, None] * stride_am + kk[None, :] * stride_ak,
                    mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
        b = tl.load(b_ptr + kk[:, None] * stride_bk + rn[None, :] * stride_bn,
                    mask=(kk[:, None] < K) & (rn[None, :] < N), other=0.0)
        if MODE == 0:
            acc += tl.dot(a, b)              # TF32
        else:
            acc += tl.dot(a, b, input_precision="ieee")
    if MODE == 3:
        acc = acc * 1.0001                   # the "1.0001 times the correct answer" mistake
    tl.store(c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn, acc,
             mask=(rm[:, None] < M) & (rn[None, :] < N))


def _mm(out, a, b, M, N, K, bm, bn, bk, warps, stages, mode=1):
    grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
    return mm_kernel[grid](out, a, b, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), out.stride(0), out.stride(1),
                           MODE=mode, BS_M=bm, BS_N=bn, BS_K=bk, num_warps=warps, num_stages=stages)


def matmul():
    """T11: the error of the reference, a TF32 answer, a 1.0001-scaled answer and one missing the last K step over the test shapes;
    the 1024^3 time of the Triton reference, torch.matmul with TF32 off, and the smaller fixed tile."""
    worst = {"ieee": 0.0, "tf32": 0.0, "scaled": 0.0, "missing": 0.0}
    for (M, N, K) in T11_CASES:
        a, b = _t11_case(M, N, K)
        expected = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)
        ta, tb = torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda()
        out = torch.empty((M, N), device="cuda")
        for mode, name in ((1, "ieee"), (0, "tf32"), (3, "scaled"), (4, "missing")):
            _mm(out, ta, tb, M, N, K, 128, 128, 32, 8, 3, mode)
            torch.cuda.synchronize()
            worst[name] = max(worst[name], float(np.abs(out.cpu().numpy() - expected).max()))
    M = N = K = 1024
    a = torch.empty((M, K), device="cuda").uniform_(-1, 1)
    b = torch.empty((K, N), device="cuda").uniform_(-1, 1)
    out = torch.empty((M, N), device="cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    ft = lambda: torch.matmul(a, b)
    ft()
    torch.cuda.synchronize()
    res = {f"{k}_max": v for k, v in worst.items()}
    res["torch_ms"] = timeit(ft)
    f = lambda: _mm(out, a, b, M, N, K, 128, 128, 32, 8, 3)
    f()
    torch.cuda.synchronize()
    res["triton_ms"] = timeit(f)
    f = lambda: _mm(out, a, b, M, N, K, 16, 64, 16, 4, 3)
    f()
    torch.cuda.synchronize()
    res["naive_ms"] = timeit(f)
    return res


# ----------------------------------------------------------------------------
# T12: a small grid of compiler configurations on three shapes, and the first call
# ----------------------------------------------------------------------------
KNOB_SHAPES = (256, 1024, 2048)
KNOB_CONFIGS = [(32, 32, 16, 4, 3), (64, 64, 16, 4, 3), (64, 64, 32, 4, 3), (64, 64, 64, 4, 4),
                (128, 64, 32, 8, 3), (128, 128, 32, 8, 3)]
KNOB_LABELS = ["32 x 32 x 16, 4 warps, 3 stages", "64 x 64 x 16, 4 warps, 3 stages", "64 x 64 x 32, 4 warps, 3 stages",
               "64 x 64 x 64, 4 warps, 4 stages", "128 x 64 x 32, 8 warps, 3 stages", "128 x 128 x 32, 8 warps, 3 stages"]


def knobs():
    """T12: the time of every configuration of the autotune list at three matrix sizes."""
    res = {}
    for S in KNOB_SHAPES:
        a = torch.empty((S, S), device="cuda").uniform_(-1, 1)
        b = torch.empty((S, S), device="cuda").uniform_(-1, 1)
        out = torch.empty((S, S), device="cuda")
        for i, (bm, bn, bk, warps, stages) in enumerate(KNOB_CONFIGS):
            f = lambda bm=bm, bn=bn, bk=bk, warps=warps, stages=stages: _mm(out, a, b, S, S, S, bm, bn, bk, warps, stages)
            f()
            torch.cuda.synchronize()
            res[f"s{S}_c{i}"] = timeit(f)
    return res


AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=warps, num_stages=stages)
    for (bm, bn, bk, warps, stages) in KNOB_CONFIGS
]


@triton.autotune(configs=AUTOTUNE_CONFIGS, key=["M", "N", "K"])
@triton.jit
def tuned_kernel(c_ptr, a_ptr, b_ptr, M, N, K,
                 stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        kk = k * BLOCK_K + rk
        a = tl.load(a_ptr + rm[:, None] * stride_am + kk[None, :] * stride_ak,
                    mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
        b = tl.load(b_ptr + kk[:, None] * stride_bk + rn[None, :] * stride_bn,
                    mask=(kk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, b, input_precision="ieee")
    tl.store(c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn, acc,
             mask=(rm[:, None] < M) & (rn[None, :] < N))


def _tuned(out, a, b, M, N, K):
    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]), triton.cdiv(N, META["BLOCK_N"]))
    return tuned_kernel[grid](out, a, b, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), out.stride(0), out.stride(1))


def autotune_first():
    """T12: the first call of the autotuned kernel (which runs every config) at 8 x 8 x 8 and at 1024^3, then the next call at 1024^3.
    Run with an empty Triton cache directory: the first call also compiles every config."""
    t0 = time.perf_counter()
    a = torch.empty((8, 8), device="cuda").uniform_(-1, 1)
    b = torch.empty((8, 8), device="cuda").uniform_(-1, 1)
    out = torch.empty((8, 8), device="cuda")
    _tuned(out, a, b, 8, 8, 8)
    torch.cuda.synchronize()
    first_8 = (time.perf_counter() - t0) * 1000
    M = N = K = 1024
    a = torch.empty((M, K), device="cuda").uniform_(-1, 1)
    b = torch.empty((K, N), device="cuda").uniform_(-1, 1)
    out = torch.empty((M, N), device="cuda")
    t0 = time.perf_counter()
    _tuned(out, a, b, M, N, K)
    torch.cuda.synchronize()
    first_1024 = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    _tuned(out, a, b, M, N, K)
    torch.cuda.synchronize()
    later_1024 = (time.perf_counter() - t0) * 1000
    return {"first_8_ms": first_8, "first_1024_ms": first_1024, "later_1024_ms": later_1024}


def overrun():
    """An unmasked kernel on n elements with BLOCK_SIZE 1024, in a buffer with 0xA5 canary bytes on both sides (as the checker does)."""
    G = 4 << 20
    rows = []
    for n in (5, 1000, 100003):
        raw = torch.full((n * 4 + 2 * G,), 0xA5, dtype=torch.uint8, device="cuda")
        out = raw[G:G + n * 4].view(torch.float32)
        a = torch.arange(1, n + 1, device="cuda", dtype=torch.float32)
        out.fill_(0)
        ten_kernel[(triton.cdiv(n, 1024),)](out, a, n, MASKED=False, BLOCK_SIZE=1024)
        torch.cuda.synchronize()
        changed = (raw[G + n * 4:] != 0xA5).nonzero().flatten()
        before = (raw[:G] != 0xA5).sum().item()
        want = (a + 10.0)
        first_n_ok = bool(torch.equal(out, want))
        elems_past = triton.cdiv(n, 1024) * 1024 - n
        rows.append({"n": n, "programs": triton.cdiv(n, 1024), "lanes_past_end": elems_past, "canary_bytes_changed_after_end": int(changed.numel()),
                     "canary_bytes_changed_before_start": int(before), "first_n_elements_correct": first_n_ok,
                     "lowest_byte_changed_after_end": int(changed.min().item()) if changed.numel() else None})
    return {"rows": rows}


# ----------------------------------------------------------------------------
# T13: the histogram, one atomic per byte against a private count per program
# ----------------------------------------------------------------------------
@triton.jit
def hist_kernel(bins_ptr, data_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    values = tl.load(data_ptr + offsets, mask=mask, other=0)
    tl.atomic_add(bins_ptr + values, 1, mask=mask)


@triton.jit
def hist_private_kernel(bins_ptr, data_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    values = tl.load(data_ptr + offsets, mask=mask, other=0)
    all_bins = tl.arange(0, 256)
    onehot = ((values[:, None] == all_bins[None, :]) & mask[:, None]).to(tl.int32)
    counts = tl.sum(onehot, axis=0)
    tl.atomic_add(bins_ptr + all_bins, counts)


def _hist_data(size, mode):
    """The same bytes as puzzles_triton/t13_histogram/test.py: uniform, or nine of ten equal 77."""
    rng = np.random.default_rng(21 + size + mode)
    data = rng.integers(0, 256, size, dtype=np.uint8)
    if mode == 1:
        pick = rng.integers(0, 10, size)
        data = np.where(pick != 0, np.uint8(77), data).astype(np.uint8)
    return data


def histogram():
    """T13: one tl.atomic_add per byte (a block of 1024) against a private count per program (blocks of 64, 128 and 256)."""
    n = 1 << 26
    res = {"n": n, "skew_value": 77, "skew_numerator": 9, "skew_denominator": 10}
    for mode, name in ((0, "uniform"), (1, "skewed")):
        data = torch.from_numpy(_hist_data(n, mode)).cuda()
        bins = torch.zeros(256, dtype=torch.uint32, device="cuda")
        f = lambda: hist_kernel[(triton.cdiv(n, 1024),)](bins, data, n, BLOCK=1024)
        f()
        torch.cuda.synchronize()
        res[f"naive_{name}"] = timeit(f)
        for bs in (64, 128, 256):
            f = lambda bs=bs: hist_private_kernel[(triton.cdiv(n, bs),)](bins, data, n, BLOCK=bs)
            f()
            torch.cuda.synchronize()
            res[f"private{bs}_{name}"] = timeit(f)
    return res


# ----------------------------------------------------------------------------
# T14: softmax accuracy and timing, and the numerical rows for the visual
# ----------------------------------------------------------------------------
@triton.jit
def softmax_single_kernel(out_ptr, in_ptr, n_rows, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(in_ptr + row * n_cols + cols, mask=mask, other=-float("inf"))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    tl.store(out_ptr + row * n_cols + cols, e / s, mask=mask)


@triton.jit
def softmax_chunk_kernel(out_ptr, in_ptr, n_rows, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    base = row * n_cols
    running = tl.full([BLOCK], -float("inf"), tl.float32)
    for start in range(0, n_cols, BLOCK):
        offsets = start + cols
        mask = offsets < n_cols
        x = tl.load(in_ptr + base + offsets, mask=mask, other=-float("inf"))
        running = tl.maximum(running, x)
    m = tl.max(running, axis=0)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, n_cols, BLOCK):
        offsets = start + cols
        mask = offsets < n_cols
        x = tl.load(in_ptr + base + offsets, mask=mask, other=-float("inf"))
        acc += tl.exp(x - m)
    s = tl.sum(acc, axis=0)
    for start in range(0, n_cols, BLOCK):
        offsets = start + cols
        mask = offsets < n_cols
        x = tl.load(in_ptr + base + offsets, mask=mask, other=-float("inf"))
        tl.store(out_ptr + base + offsets, tl.exp(x - m) / s, mask=mask)


@triton.jit
def softmax_nomax_kernel(out_ptr, in_ptr, n_rows, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(in_ptr + row * n_cols + cols, mask=mask, other=-float("inf"))
    e = tl.exp(x)
    s = tl.sum(e, axis=0)
    tl.store(out_ptr + row * n_cols + cols, e / s, mask=mask)


@triton.jit
def softmax_pair_kernel(plain_ptr, stable_ptr, exp_ptr, sum_ptr, x_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < 3
    x = tl.load(x_ptr + offs, mask=mask, other=-float("inf"))
    e = tl.exp(x)
    s = tl.sum(e, axis=0)
    tl.store(plain_ptr + offs, e / s, mask=mask)
    tl.store(exp_ptr + offs, e, mask=mask)
    m = tl.max(x, axis=0)
    es = tl.exp(x - m)
    ss = tl.sum(es, axis=0)
    tl.store(stable_ptr + offs, es / ss, mask=mask)
    tl.store(sum_ptr, s)


def _softmax_input(rows, cols, lo, hi, seed):
    return np.random.default_rng(seed).uniform(lo, hi, rows * cols).astype(np.float32).reshape(rows, cols)


def _softmax_expected(x):
    xd = x.astype(np.float64)
    m = xd.max(axis=1, keepdims=True)
    e = np.exp(xd - m)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


SOFTMAX_CASES = [(1, 4, -2.0, 2.0, 22), (7, 257, -10.0, 10.0, 31), (4, 1000, -100.0, 100.0, 44),
                 (3, 300, -300.0, -200.0, 55), (2, 5000, -5.0, 5.0, 66), (2, 300, 900.0, 1000.0, 77),
                 (2048, 4096, -5.0, 5.0, 88)]
SOFTMAX_SHIFTS = [-200, -150, -110, -104, -103, -100, -95, -90, -88, -80, -50, -10, 0,
                  10, 50, 80, 85, 86, 87, 88, 89, 90, 100, 150, 200]


def _jnum(v):
    v = float(v)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return float("%.9g" % v)


def softmax():
    """T14: the reference's error, the no-max error, the 1.0001-scaled error, times, and the GPU softmax rows."""
    ref_worst = scaled_worst = nomax_finite_worst = 0.0
    nomax_nonfinite = 0
    for rows, cols, lo, hi, seed in SOFTMAX_CASES:
        x = _softmax_input(rows, cols, lo, hi, seed)
        expected = _softmax_expected(x)
        tx = torch.from_numpy(x).cuda()
        out = torch.empty_like(tx)
        block = triton.next_power_of_2(cols)
        warps = 8 if block >= 2048 else 4
        softmax_single_kernel[(rows,)](out, tx, rows, cols, BLOCK=block, num_warps=warps)
        torch.cuda.synchronize()
        got = out.cpu().numpy()
        ref_worst = max(ref_worst, float(np.abs(got - expected).max()))
        scaled_worst = max(scaled_worst, float(np.abs(got * np.float32(1.0001) - expected).max()))
        softmax_nomax_kernel[(rows,)](out, tx, rows, cols, BLOCK=block, num_warps=warps)
        torch.cuda.synchronize()
        got = out.cpu().numpy()
        bad = int((~np.isfinite(got)).sum())
        nomax_nonfinite += bad
        if bad == 0:
            nomax_finite_worst = max(nomax_finite_worst, float(np.abs(got - expected).max()))
    res = {"ref_max": ref_worst, "nomax_max": nomax_finite_worst, "nomax_nonfinite": nomax_nonfinite,
           "scaled_max": scaled_worst}

    rows, cols = 2048, 4096
    x = _softmax_input(rows, cols, -5.0, 5.0, 88)
    tx = torch.from_numpy(x).cuda()
    out = torch.empty_like(tx)
    f = lambda: softmax_single_kernel[(rows,)](out, tx, rows, cols, BLOCK=4096, num_warps=8)
    f()
    torch.cuda.synchronize()
    res["ref_ms"] = timeit(f)
    for bs in (16, 32, 64, 128, 256):
        f = lambda bs=bs: softmax_chunk_kernel[(rows,)](out, tx, rows, cols, BLOCK=bs, num_warps=4)
        f()
        torch.cuda.synchronize()
        res[f"b{bs}_ms"] = timeit(f)
    res["n"] = rows * cols

    rows_out = []
    for s in SOFTMAX_SHIFTS:
        x = torch.tensor([1.0 + s, 2.0 + s, 3.0 + s], dtype=torch.float32, device="cuda")
        plain = torch.empty(3, device="cuda")
        stable = torch.empty(3, device="cuda")
        exps = torch.empty(3, device="cuda")
        total = torch.empty(1, device="cuda")
        softmax_pair_kernel[(1,)](plain, stable, exps, total, x, BLOCK=4)
        torch.cuda.synchronize()
        rows_out.append({"key": (f"p{s}" if s >= 0 else f"n{-s}"), "shift": s,
                         "exp": [_jnum(v) for v in exps.cpu().tolist()],
                         "sum": _jnum(total.cpu().item()),
                         "plain": [_jnum(v) for v in plain.cpu().tolist()],
                         "max": _jnum(x.max().item()),
                         "stable": [_jnum(v) for v in stable.cpu().tolist()]})
    res["numerics"] = rows_out
    return res


# ----------------------------------------------------------------------------
# T15: layer norm, the reference's error and the wrong-mask errors, plus timing
# ----------------------------------------------------------------------------
@triton.jit
def layernorm_kernel(out_ptr, x_ptr, w_ptr, b_ptr, n_rows, n_cols, eps, MODE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    base = row * n_cols
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, n_cols, BLOCK):
        offsets = start + cols
        mask = offsets < n_cols
        x = tl.load(x_ptr + base + offsets, mask=mask, other=0.0)
        acc += x
    mean = tl.sum(acc, axis=0) / n_cols
    var_acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, n_cols, BLOCK):
        offsets = start + cols
        mask = offsets < n_cols
        x = tl.load(x_ptr + base + offsets, mask=mask, other=0.0)
        if MODE == 2:
            d = x - mean                        # a masked lane adds mean * mean: the mistake
        else:
            d = tl.where(mask, x - mean, 0.0)
        var_acc += d * d
    if MODE == 1:
        mean = tl.sum(acc, axis=0) / BLOCK      # empty lanes count: the mistake
        var = tl.sum(var_acc, axis=0) / BLOCK
    elif MODE == 3:
        var = tl.sum(var_acc, axis=0) / (n_cols - 1)   # unbiased instead of biased: the mistake
    else:
        var = tl.sum(var_acc, axis=0) / n_cols
    inv = 1.0 / tl.sqrt(var + eps)
    for start in range(0, n_cols, BLOCK):
        offsets = start + cols
        mask = offsets < n_cols
        x = tl.load(x_ptr + base + offsets, mask=mask, other=0.0)
        w = tl.load(w_ptr + offsets, mask=mask, other=0.0)
        b = tl.load(b_ptr + offsets, mask=mask, other=0.0)
        d = tl.where(mask, x - mean, 0.0)
        y = d * inv * w + b
        if MODE == 4:
            y = y * 1.0001                      # the scaled answer: the mistake
        tl.store(out_ptr + base + offsets, y, mask=mask)


def _ln_case(rows, cols, seed, constant=None, lo=-1.0, hi=1.0):
    if constant is None:
        x = np.random.default_rng(seed).uniform(lo, hi, rows * cols).astype(np.float32).reshape(rows, cols)
    else:
        x = np.full((rows, cols), constant, dtype=np.float32)
    w = np.random.default_rng(seed + 1).uniform(-1.0, 1.0, cols).astype(np.float32)
    b = np.random.default_rng(seed + 2).uniform(-1.0, 1.0, cols).astype(np.float32)
    xd = x.astype(np.float64)
    mean = xd.mean(axis=1, keepdims=True)
    var = ((xd - mean) ** 2).mean(axis=1, keepdims=True)
    expected = ((xd - mean) / np.sqrt(var + 1e-5) * w.astype(np.float64) + b.astype(np.float64)).astype(np.float32)
    return x, w, b, expected


LN_CASES = [(4, 1, 101, None), (3, 3, 102, None), (5, 7, 103, None), (4, 300, 104, None),
            (2, 1000, 105, None), (2, 5000, 106, None), (3, 512, 107, 2.5), (3, 1000, 109, None, -2.5, 2.5),
            (2048, 4096, 108, None)]


def layernorm():
    """T15: the reference's error, the divide-by-BLOCK error, the unmasked-variance error, the unbiased error and times."""
    worst = {"ref": 0.0, "block": 0.0, "unmasked": 0.0, "unbiased": 0.0, "scaled": 0.0}
    for case in LN_CASES:
        rows, cols, seed, constant = case[:4]
        lo, hi = (case[4], case[5]) if len(case) > 4 else (-1.0, 1.0)
        x, w, b, expected = _ln_case(rows, cols, seed, constant, lo, hi)
        tx, tw, tb = torch.from_numpy(x).cuda(), torch.from_numpy(w).cuda(), torch.from_numpy(b).cuda()
        out = torch.empty_like(tx)
        for mode, name in ((0, "ref"), (1, "block"), (2, "unmasked"), (3, "unbiased"), (4, "scaled")):
            layernorm_kernel[(rows,)](out, tx, tw, tb, rows, cols, 1e-5, MODE=mode, BLOCK=4096, num_warps=8)
            torch.cuda.synchronize()
            got = out.cpu().numpy()
            worst[name] = max(worst[name], float(np.abs(got - expected).max()))
    res = {f"{k}_max": v for k, v in worst.items()}

    rows, cols = 2048, 4096
    x, w, b, _ = _ln_case(rows, cols, 108)
    tx, tw, tb = torch.from_numpy(x).cuda(), torch.from_numpy(w).cuda(), torch.from_numpy(b).cuda()
    out = torch.empty_like(tx)
    f = lambda: layernorm_kernel[(rows,)](out, tx, tw, tb, rows, cols, 1e-5, MODE=0, BLOCK=4096, num_warps=8)
    f()
    torch.cuda.synchronize()
    res["ref_ms"] = timeit(f)
    for bs in (16, 32, 64, 128, 256, 1024):
        f = lambda bs=bs: layernorm_kernel[(rows,)](out, tx, tw, tb, rows, cols, 1e-5, MODE=0, BLOCK=bs, num_warps=4)
        f()
        torch.cuda.synchronize()
        res[f"b{bs}_ms"] = timeit(f)
    res["n"] = rows * cols
    return res


# ----------------------------------------------------------------------------
# T16: attention, its accuracy against three wrong versions, timing, and the online example
# ----------------------------------------------------------------------------
@triton.jit
def attn_bench_kernel(out_ptr, q_ptr, k_ptr, v_ptr, n, d, scale,
                      stride_qm, stride_qd, stride_km, stride_kd,
                      stride_vm, stride_vd, stride_om, stride_od,
                      MODE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, BD)
    q = tl.load(q_ptr + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
                mask=(offs_m[:, None] < n) & (offs_d[None, :] < d), other=0.0)
    m_i = tl.full([BM], -float("inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, BD], tl.float32)
    steps = tl.cdiv(n, BN)
    if MODE == 3:
        steps = tl.cdiv(n, BN) - 1                # skip the last key block: the mistake
    for step in range(0, steps):
        start = step * BN
        offs_n = start + tl.arange(0, BN)
        k = tl.load(k_ptr + offs_d[:, None] * stride_kd + offs_n[None, :] * stride_km,
                    mask=(offs_d[:, None] < d) & (offs_n[None, :] < n), other=0.0)
        if MODE == 1:
            qk = tl.dot(q, k) * scale              # the default is TF32: the mistake
        else:
            qk = tl.dot(q, k, input_precision="ieee") * scale
        qk = tl.where(offs_n[None, :] < n, qk, -float("inf"))
        if MODE == 2:
            p = tl.exp(qk)                         # no maximum subtraction: the mistake
            l_i += tl.sum(p, axis=1)
        else:
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            m_i = m_new
        v = tl.load(v_ptr + offs_n[:, None] * stride_vm + offs_d[None, :] * stride_vd,
                    mask=(offs_n[:, None] < n) & (offs_d[None, :] < d), other=0.0)
        if MODE == 1:
            acc += tl.dot(p, v)                    # TF32 in both products: the mistake
        else:
            acc += tl.dot(p, v, input_precision="ieee")
    acc = acc / l_i[:, None]
    if MODE == 4:
        acc = acc * 1.0001                         # the scaled answer: the mistake
    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od, acc,
             mask=(offs_m[:, None] < n) & (offs_d[None, :] < d))


@triton.jit
def attn_scores_bench_kernel(s_ptr, q_ptr, k_ptr, n, d, scale,
                             stride_qm, stride_qd, stride_km, stride_kd, stride_sm, stride_sn,
                             BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, BD)
    q = tl.load(q_ptr + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
                mask=(offs_m[:, None] < n) & (offs_d[None, :] < d), other=0.0)
    k = tl.load(k_ptr + offs_d[:, None] * stride_kd + offs_n[None, :] * stride_km,
                mask=(offs_d[:, None] < d) & (offs_n[None, :] < n), other=0.0)
    tl.store(s_ptr + offs_m[:, None] * stride_sm + offs_n[None, :] * stride_sn,
             tl.dot(q, k, input_precision="ieee") * scale,
             mask=(offs_m[:, None] < n) & (offs_n[None, :] < n))


@triton.jit
def attn_softmax_v_bench_kernel(out_ptr, s_ptr, v_ptr, n, d,
                                stride_sm, stride_sn, stride_vm, stride_vd, stride_om, stride_od,
                                BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, BD)
    m_i = tl.full([BM], -float("inf"), tl.float32)
    for start in range(0, n, BN):
        offs_n = start + tl.arange(0, BN)
        s = tl.load(s_ptr + offs_m[:, None] * stride_sm + offs_n[None, :] * stride_sn,
                    mask=(offs_m[:, None] < n) & (offs_n[None, :] < n), other=-float("inf"))
        m_i = tl.maximum(m_i, tl.max(s, axis=1))
    l_i = tl.zeros([BM], tl.float32)
    for start in range(0, n, BN):
        offs_n = start + tl.arange(0, BN)
        s = tl.load(s_ptr + offs_m[:, None] * stride_sm + offs_n[None, :] * stride_sn,
                    mask=(offs_m[:, None] < n) & (offs_n[None, :] < n), other=-float("inf"))
        l_i += tl.sum(tl.exp(s - m_i[:, None]), axis=1)
    acc = tl.zeros([BM, BD], tl.float32)
    for start in range(0, n, BN):
        offs_n = start + tl.arange(0, BN)
        s = tl.load(s_ptr + offs_m[:, None] * stride_sm + offs_n[None, :] * stride_sn,
                    mask=(offs_m[:, None] < n) & (offs_n[None, :] < n), other=-float("inf"))
        p = tl.exp(s - m_i[:, None]) / l_i[:, None]
        v = tl.load(v_ptr + offs_n[:, None] * stride_vm + offs_d[None, :] * stride_vd,
                    mask=(offs_n[:, None] < n) & (offs_d[None, :] < d), other=0.0)
        acc += tl.dot(p, v, input_precision="ieee")
    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od, acc,
             mask=(offs_m[:, None] < n) & (offs_d[None, :] < d))


ATTN_CASES = [(1, 16, -1.0, 1.0, 161), (17, 16, -1.0, 1.0, 162), (100, 32, -1.0, 1.0, 163),
              (300, 64, -1.0, 1.0, 164), (64, 16, 5.0, 10.0, 165), (1024, 64, -1.0, 1.0, 166)]


def _attn_case(n, d, lo, hi, seed):
    q = np.random.default_rng(seed).uniform(lo, hi, n * d).astype(np.float32).reshape(n, d)
    k = np.random.default_rng(seed + 1).uniform(lo, hi, n * d).astype(np.float32).reshape(n, d)
    v = np.random.default_rng(seed + 2).uniform(-1.0, 1.0, n * d).astype(np.float32).reshape(n, d)
    qd, kd, vd = q.astype(np.float64), k.astype(np.float64), v.astype(np.float64)
    scores = (qd @ kd.T) / (d ** 0.5)
    scores -= scores.max(axis=1, keepdims=True)
    p = np.exp(scores)
    p /= p.sum(axis=1, keepdims=True)
    return q, k, v, (p @ vd).astype(np.float32)


def _attn_run(out, q, k, v, n, d, mode, bm=16, bn=64, warps=4, stages=3):
    bd = max(16, triton.next_power_of_2(d))
    grid = (triton.cdiv(n, bm),)
    attn_bench_kernel[grid](out, q, k, v, n, d, 1.0 / (d ** 0.5),
                            q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                            v.stride(0), v.stride(1), out.stride(0), out.stride(1),
                            MODE=mode, BM=bm, BN=bn, BD=bd, num_warps=warps, num_stages=stages)


def _attn_stale_case():
    """The test with q all ones, K zeros then 100 and d = 16: the second key block scores 400."""
    n, d = 128, 16
    q = np.ones((n, d), dtype=np.float32)
    k = np.zeros((n, d), dtype=np.float32)
    k[n // 2:] = 100.0
    v = np.random.default_rng(167).uniform(-1.0, 1.0, n * d).astype(np.float32).reshape(n, d)
    return q, k, v, _attn_expected(q, k, v, d)


def _attn_expected(q, k, v, d):
    qd, kd, vd = q.astype(np.float64), k.astype(np.float64), v.astype(np.float64)
    scores = (qd @ kd.T) / (d ** 0.5)
    scores -= scores.max(axis=1, keepdims=True)
    p = np.exp(scores)
    p /= p.sum(axis=1, keepdims=True)
    return (p @ vd).astype(np.float32)


def attention():
    """T16: the reference's error, the TF32, no-max, skipped-key and 1.0001-scaled errors, and times."""
    worst = {"ref": 0.0, "tf32": 0.0, "nomax_finite": 0.0, "skip_key": 0.0, "scaled": 0.0}
    nomax_nonfinite = 0
    cases = [_attn_case(*case) for case in ATTN_CASES] + [_attn_stale_case()]
    for q, k, v, expected in cases:
        n, d = q.shape
        tq, tk, tv = torch.from_numpy(q).cuda(), torch.from_numpy(k).cuda(), torch.from_numpy(v).cuda()
        out = torch.empty((n, d), device="cuda")
        for mode, name in ((0, "ref"), (1, "tf32"), (2, "nomax"), (3, "skip_key"), (4, "scaled")):
            _attn_run(out, tq, tk, tv, n, d, mode)
            torch.cuda.synchronize()
            got = out.cpu().numpy()
            bad = int((~np.isfinite(got)).sum())
            if name == "nomax":
                nomax_nonfinite += bad
                if bad == 0:
                    worst["nomax_finite"] = max(worst["nomax_finite"], float(np.abs(got - expected).max()))
            else:
                worst[name] = max(worst[name], float(np.abs(got - expected).max()))
    res = {"ref_max": worst["ref"], "tf32_max": worst["tf32"], "nomax_max": worst["nomax_finite"],
           "nomax_nonfinite": nomax_nonfinite, "skip_key_max": worst["skip_key"], "scaled_max": worst["scaled"]}

    # The query rows past the last whole BLOCK_M are never written. Show what that leaves.
    n, d, lo, hi, seed = 300, 64, -1.0, 1.0, 164
    q, k, v, expected = _attn_case(n, d, lo, hi, seed)
    tq, tk, tv = torch.from_numpy(q).cuda(), torch.from_numpy(k).cuda(), torch.from_numpy(v).cuda()
    out = torch.full((n, d), 3.39615e38, device="cuda")
    attn_bench_kernel[(n // 16,)](out, tq, tk, tv, n, d, 1.0 / (d ** 0.5),
                                  tq.stride(0), tq.stride(1), tk.stride(0), tk.stride(1),
                                  tv.stride(0), tv.stride(1), out.stride(0), out.stride(1),
                                  MODE=0, BM=16, BN=64, BD=max(16, triton.next_power_of_2(d)),
                                  num_warps=4, num_stages=3)
    torch.cuda.synchronize()
    res["skip_row_rows"] = n - (n // 16) * 16
    res["skip_row_max"] = float(np.abs(out.cpu().numpy() - expected).max())

    n, d = 1024, 64
    q, k, v, _ = _attn_case(n, d, -1.0, 1.0, 166)
    tq, tk, tv = torch.from_numpy(q).cuda(), torch.from_numpy(k).cuda(), torch.from_numpy(v).cuda()
    out = torch.empty((n, d), device="cuda")
    f = lambda: _attn_run(out, tq, tk, tv, n, d, 0)
    f()
    torch.cuda.synchronize()
    res["ref_ms"] = timeit(f)

    # The naive online kernel: the same scheme with 16 x 16 blocks, so four times as many key blocks.
    f = lambda: _attn_run(out, tq, tk, tv, n, d, 0, bm=16, bn=16)
    f()
    torch.cuda.synchronize()
    res["naive_ms"] = timeit(f)

    # The refused full score matrix, kept as the measurement behind the rule.
    scores = torch.empty((n, n), device="cuda")

    def naive():
        attn_scores_bench_kernel[(triton.cdiv(n, 32), triton.cdiv(n, 64))](
            scores, tq, tk, n, d, 1.0 / (d ** 0.5),
            tq.stride(0), tq.stride(1), tk.stride(0), tk.stride(1), scores.stride(0), scores.stride(1),
            BM=32, BN=64, BD=64, num_warps=8, num_stages=2)
        attn_softmax_v_bench_kernel[(triton.cdiv(n, 64),)](
            out, scores, tv, n, d, scores.stride(0), scores.stride(1), tv.stride(0), tv.stride(1),
            out.stride(0), out.stride(1), BM=64, BN=64, BD=64, num_warps=8, num_stages=2)

    naive()
    torch.cuda.synchronize()
    res["full_ms"] = timeit(naive)
    res["n"] = n
    res["d"] = d
    res["online"] = _online_example()
    return res


def _online_example():
    """The online-softmax update on a tiny example, computed in float32 by this script (not measured on the GPU)."""
    q = np.array([1.0, 0.5], dtype=np.float32)
    k = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
    v = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.5]], dtype=np.float32)
    scale = np.float32(1.0 / np.sqrt(2.0))
    s = (k @ q).astype(np.float32) * scale
    b1, b2 = s[:2], s[2:]
    e1 = np.exp(b1 - b1.max()).astype(np.float32)
    l1 = np.float32(e1.sum())
    a1 = (e1[:, None] * v[:2]).astype(np.float32).sum(axis=0)
    m2 = np.float32(max(b1.max(), b2.max()))
    alpha = np.float32(np.exp(b1.max() - m2))
    e2 = np.exp(b2 - m2).astype(np.float32)
    l2 = np.float32(l1 * alpha + e2.sum())
    a2 = (a1 * alpha + (e2[:, None] * v[2:]).astype(np.float32).sum(axis=0)).astype(np.float32)
    out = (a2 / l2).astype(np.float32)
    r = lambda x: round(float(x), 4)
    return {"q": [r(x) for x in q], "v": [[r(x) for x in row] for row in v], "scores": [r(x) for x in s],
            "m1": r(b1.max()), "l1": r(l1), "acc1": [r(x) for x in a1],
            "alpha": r(alpha), "m2": r(m2), "l2": r(l2), "acc2": [r(x) for x in a2],
            "out": [r(x) for x in out]}


if __name__ == "__main__":
    what = sys.argv[1]
    out = globals()[what]()
    p = torch.cuda.get_device_properties(0)
    print("PZBENCH " + json.dumps({"what": what, "device": p.name, "torch": torch.__version__, "triton": triton.__version__, **out}))
