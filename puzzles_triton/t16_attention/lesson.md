# Puzzle T16: Attention

## What you will be able to do

Compute single-head attention with the online softmax, so the full n x n score matrix is never stored.

## See it

**Attention** turns query rows into weighted sums of value rows. A **head** is one Q, K and V set; the **sequence length** n is its number of rows, and d its width.

For one query row, score key i as `q · k[i] / sqrt(d)`, softmax the scores, and weight the value rows. The **online softmax** keeps `m_i` [BLOCK_M] and `l_i` [BLOCK_M]. Its [[accumulator|accumulator]] `acc` and `out` have shape [BLOCK_M, BLOCK_D].

```viz
{"type": "step-kernel", "title": "The running maximum, sum and accumulator over two key blocks", "code": {"triton": "m_i = -inf; l_i = 0; acc = 0\nqk = q @ K[block].T * scale\nm_new = max(m_i, max(qk)); alpha = exp(m_i - m_new)\nl_i = l_i * alpha + sum(exp(qk - m_new))\nacc = acc * alpha + exp(qk - m_new) @ V[block]\nout = acc / l_i"},
 "state": {"q": [1.0, 0.5], "qk": [null, null], "v": [[null, null], [null, null], [null, null], [null, null]], "m_i": null, "l_i": null, "alpha": null, "acc": [null, null], "out": [null, null]},
 "steps": [{"line": 1, "who": "the program for the query row", "note": "Nothing has been seen yet.", "set": {"m_i": "-inf", "l_i": 0, "acc[0]": 0, "acc[1]": 0}},
           {"line": 2, "who": "the same program", "note": "The first key block gives two scores.", "set": {"qk[0]": 0.7071, "qk[1]": 0.3536}},
           {"line": 3, "who": "the same program", "note": "The running maximum becomes the larger score. The first alpha is exp(-inf - m) = 0.", "set": {"m_i": 0.7071, "alpha": 0}},
           {"line": 4, "who": "the same program", "note": "The first block's sum.", "set": {"l_i": 1.7022}},
           {"line": 5, "who": "the same program", "note": "Load the first two V rows and add their weighted sum.", "set": {"v[0][0]": 1.0, "v[0][1]": 0.0, "v[1][0]": 0.0, "v[1][1]": 1.0, "acc[0]": 1.0, "acc[1]": 0.7022}},
           {"line": 2, "who": "the same program", "note": "The second key block gives a larger score.", "set": {"qk[0]": 1.0607, "qk[1]": -0.7071}},
           {"line": 3, "who": "the same program", "note": "The maximum rises, so alpha is below 1.", "set": {"m_i": 1.0607, "alpha": 0.7022}},
           {"line": 4, "who": "the same program", "note": "The old sum is rescaled, then the new block is added.", "set": {"l_i": 2.366}},
           {"line": 5, "who": "the same program", "note": "Rescale acc, then add the last two V rows.", "set": {"v[2][0]": 1.0, "v[2][1]": 1.0, "v[3][0]": -1.0, "v[3][1]": 0.5, "acc[0]": 1.5315, "acc[1]": 1.5784}},
           {"line": 6, "who": "the same program", "note": "Divide by the new sum.", "set": {"out[0]": 0.6473, "out[1]": 0.6671}}]}
```

The example's numbers are the `online` measurement in `data.json`.

## The idea

One [[program]] owns `BLOCK_M` query rows and loops over the keys in [[block|blocks]] of `BLOCK_N`. The score block is `qk = tl.dot(q, k) * scale`, of shape [BLOCK_M, BLOCK_N]. Keys past `n` are masked to `-inf`, then:

- `m_new = max(m_i, row max of qk)` and `alpha = exp(m_i - m_new)`
- `p = tl.exp(qk - m_new[:, None])`
- `l_i = l_i * alpha + tl.sum(p, axis=1)`
- `acc = acc * alpha[:, None] + tl.dot(p, v)`
- `m_i = m_new`

At the end, `out = acc / l_i[:, None]`; every exponent is at most 0, so `exp` never overflows, and the n x n matrix never reaches [[global memory]].

Measured on the {{times.machine.gpu}} for n = {{times.n}} and d = {{times.d}}:

```viz
{"type": "chart-measured", "title": "Attention: the online reference (16 x 64 blocks), a legal 16 x 16 online kernel, and the refused full matrix", "data": "times", "series": ["ref_ms", "naive_ms", "full_ms"], "relativeTo": "ref_ms"}
```

The reference took {{times.series.ref_ms.value : 4}} ms. A legal online [[kernel]] with 16 x 16 blocks took {{times.series.naive_ms.value : 4}} ms, {{times.series.naive_ms.value / times.series.ref_ms.value : 2}} times as long: four times as many key blocks.

Its largest error over the seven shapes was {{accuracy.series.ref_max.value}}; a [[TF32]] answer reached {{accuracy.series.tf32_max.value}}, a skipped last block {{accuracy.series.skip_key_max.value : 2}}, and the 1.0001-scaled answer {{accuracy.series.scaled_max.value}}.

## The code you need

```python compile
@triton.jit
def attention_kernel(out_ptr, q_ptr, k_ptr, v_ptr, n, d, scale,
                     stride_qm, stride_qd, stride_km, stride_kd,
                     stride_vm, stride_vd, stride_om, stride_od,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    # 1. this program's query rows; load Q with a mask and other=0.0
    # 2. m_i = -inf (shape [BLOCK_M]), l_i = 0, acc = 0 (shape [BLOCK_M, BLOCK_D])
    # 3. for each block of keys: load K transposed, qk = tl.dot(q, k) * scale
    # 4. mask the empty keys to -inf, then m_new and alpha
    # 5. p = exp(qk - m_new[:, None]); update l_i and acc with alpha
    # 6. load V for the same keys, acc += tl.dot(p, v, input_precision="ieee")
    # 7. m_i = m_new; after the loop store acc / l_i[:, None] with the query mask
    pass


def attention(out, q, k, v, seq_len, head_dim):
    # 8. block sizes, scale = 1 / sqrt(head_dim), the grid, the strides, and the launch
    pass
```

- Load K with `offs_d[:, None]` and `offs_n[None, :]`, so its shape is `BLOCK_D` x `BLOCK_N`. This is K^T, and `tl.dot` contracts the last axis of `q` with the first axis of `k`.
- `tl.max(qk, axis=1)` and `tl.sum(p, axis=1)` reduce one key block to one value per query row.
- Load Q, K and V with `other=0.0`. A padded row of Q scores 0, and a padded [[lane]] of K or V adds nothing to `tl.dot`.
- Every `tl.load` and `tl.store` needs a [[mask]], including `offs_d < d` when d is a power of two. Every masked load needs `other=`, and every `tl.dot` needs `input_precision="ieee"`.
- Pass `q.stride(0)`, `q.stride(1)`, and the same for k, v and out; compute `scale` with `head_dim ** 0.5`, since `math.sqrt` is refused.
- The [[grid]] has `triton.cdiv(seq_len, BLOCK_M)` programs. The launch function allocates nothing: an n x n `torch.empty` is refused.

## Your task

Write `attention_kernel` and `attention(out, q, k, v, seq_len, head_dim)`.

- `q`, `k`, `v` and `out` are `seq_len` x `head_dim` float32 matrices in row-major order. `n` in the signature is `seq_len`; `head_dim` is 16, 32 or 64.
- Tests use n = 1, 17, 100 and 300 with d = 16, 16, 32 and 64. Two more use n = 64 with values in [5, 10] and n = 1024 with d = 64 timed. A third uses n = 128: half the keys score 0, half 400.
- Tolerance: absolute error at most 4 times {{accuracy.series.ref_max.value}}, with rtol 0, against the float64 answer.
- Tests are 50 points, the memory check 20 and perf 30. Allowed imports: triton, torch, math.
- The memory check fills a [[guard zone]] with a pattern, reads it again, reports illegal-address errors, and checks the inputs unchanged. It does not cover [[out of bounds|out-of-bounds]] reads, small overruns inside allocator blocks, or writes that land beyond a [[guard zone]], skipping over it. It cannot see [[race condition|races]].
- Perf is scored against the reference time: 30 points within 15 percent, less for slower tiers.

## Common mistakes

- **No running maximum.** `exp(score)` overflows when the scores are large, and the output is [[NaN]]. The checker said "{{checks.runs.no_max_shift.message}}" ({{checks.runs.no_max_shift.verdict}}).
- **`tl.dot` without `input_precision="ieee"`.** Triton uses TF32, which keeps 10 [[mantissa]] bits. The checker said "{{checks.runs.tf32_dot.message}}" ({{checks.runs.tf32_dot.verdict}}).
- **A key loop that stops one block early.** The last key block, partial or full, never enters; for n = 1 and 17 it is the only block. The checker said "{{checks.runs.skip_last_key_block.message}}" ({{checks.runs.skip_last_key_block.verdict}}).

:::details Going deeper
`BLOCK_D` is the next power of two at least `head_dim` (16, 32 or 64 here). 16 is the smallest head size tested, not a limit of `tl.dot`. Triton also accepts an 8 x 8 x 8 product with K at least 8.

The [5, 10] and stale-block tests catch a missing or stale maximum; n = 17, 100 and 300 catch a dropped last block. The refused full matrix took {{times.series.full_ms.value : 4}} ms.

At n = 1024, `BLOCK_M = 16` starts 64 programs, enough to keep the GPU busy. A larger `BLOCK_M` leaves parts of the GPU idle, and `BLOCK_N` above 64 with the default stages can exceed the shared-memory limit.

[CUDA Puzzle 22](#/puzzles/p22_softmax) shows the row-wise softmax and its block reductions; [CUDA Puzzle 23](#/puzzles/p23_wmma_gemm) shows the tensor-core matrix multiply. A CUDA version would keep one query block per [[block]], use [[shared memory]] for the key and value blocks, and do the same running update. Triton writes the two `tl.dot` calls and the running values directly; `input_precision="ieee"` keeps the multiply in float32 instead of [[TF32]].
:::
