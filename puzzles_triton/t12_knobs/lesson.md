# Puzzle T12: Compiler knobs

## What you will be able to do

Let `triton.autotune` try block sizes, warps and stages per shape, and read the spread of the timings.

## See it

**Autotune** is a search over launch configurations for one [[kernel]]. Give it **triton.Config** entries with [[block|block sizes]], `num_warps` and `num_stages`; it runs each and keeps the fastest.

**`num_warps`** is how many 32-lane [[warp|warps]] run one program. **`num_stages`** is how many K steps the compiler keeps in flight. A bigger [[tile]] or more stages need more [[shared memory]]; too much makes the launch fail.

```viz
{"type": "step-kernel", "title": "The first call tries each configuration", "code": {"triton": "for cfg in CONFIGS:\n    times[cfg] = run(cfg)\nbest = min(times, key=times.get)\nrun(best)   # later calls reuse it"}, "state": {"configs": ["32 x 32 x 16", "64 x 64 x 16", "128 x 128 x 32"], "tried": [null, null, null], "best": null}, "steps": [{"line": 2, "who": "autotune", "note": "It runs the first configuration and times it.", "set": {"tried[0]": "tried"}}, {"line": 2, "who": "autotune", "note": "It runs the second configuration and times it.", "set": {"tried[1]": "tried"}}, {"line": 2, "who": "autotune", "note": "It runs the third configuration and times it.", "set": {"tried[2]": "tried"}}, {"line": 3, "who": "autotune", "note": "It keeps the fastest configuration for this shape.", "set": {"best": "128 x 128 x 32"}}, {"line": 4, "who": "autotune", "note": "Later calls with the same M, N and K go straight to the winner.", "read": ["best"]}]}
```

Configurations (c0 to c5):

```text
c0 | 32 x 32 x 16   | 4 warps | 3 stages
c1 | 64 x 64 x 16   | 4 warps | 3 stages
c2 | 64 x 64 x 32   | 4 warps | 3 stages
c3 | 64 x 64 x 64   | 4 warps | 4 stages
c4 | 128 x 64 x 32  | 8 warps | 3 stages
c5 | 128 x 128 x 32 | 8 warps | 3 stages
```

Measured on the {{shape256.machine.gpu}} at 256 x 256 x 256:

```viz
{"type": "chart-measured", "title": "Six configurations at 256 x 256 x 256", "data": "shape256", "series": ["s256_c0", "s256_c1", "s256_c2", "s256_c3", "s256_c4", "s256_c5"], "relativeTo": "s256_c3"}
```

Bars span min to max over {{shape256.rounds}} rounds; values are medians. The fastest was {{shape256.winner}} at {{shape256.winner_value : 4}} ms. The 128 x 128 [[tile]] took {{shape256.series.s256_c5.value : 4}} ms, {{shape256.series.s256_c5.value / shape256.winner_value : 1}} times the fastest.

## The idea

At 256 the 128 x 128 tile has only four programs, too few for the GPU. At 1024 it has 64 and reuses each loaded tile more.

At 1024 x 1024 x 1024 the 128 x 128 tile won at {{shape1024.winner_value : 4}} ms. The 32 x 32 tile took {{shape1024.series.s1024_c0.value : 4}} ms:

```viz
{"type": "chart-measured", "title": "Six configurations at 1024 x 1024 x 1024", "data": "shape1024", "series": ["s1024_c0", "s1024_c1", "s1024_c2", "s1024_c3", "s1024_c4", "s1024_c5"], "relativeTo": "s1024_c5"}
```

At 2048 the tile won: {{shape2048.winner_value : 4}} ms against {{shape2048.series.s2048_c0.value : 4}} ms for the 32 x 32 tile:

```viz
{"type": "chart-measured", "title": "Six configurations at 2048 x 2048 x 2048", "data": "shape2048", "series": ["s2048_c0", "s2048_c1", "s2048_c2", "s2048_c3", "s2048_c4", "s2048_c5"], "relativeTo": "s2048_c5"}
```

The first call is slow. With nothing compiled yet, 8 x 8 x 8 took {{first_call.series.first_8_ms.value / 1000 : 2}} s while it compiled and tried all six configurations. The first 1024 x 1024 x 1024 call took {{first_call.series.first_1024_ms.value / 1000 : 2}} s to tune; the next took {{first_call.series.later_1024_ms.value : 4}} ms.

## The code you need

The syntax on a different kernel: a masked scale-and-shift.

```python compile
CONFIGS = [
    triton.Config({"BLOCK": 256}, num_warps=4, num_stages=1),
    triton.Config({"BLOCK": 1024}, num_warps=8, num_stages=1),
]


@triton.autotune(configs=CONFIGS, key=["n"])
@triton.jit
def scale_kernel(out_ptr, a_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(out_ptr + offsets, tl.load(a_ptr + offsets, mask=mask, other=0.0) * 2.0, mask=mask)


def scale(out, a, n):
    grid = lambda META: (triton.cdiv(n, META["BLOCK"]),)
    scale_kernel[grid](out, a, n)
```

- A `triton.Config` holds the sizes as a dict, plus `num_warps` and `num_stages`; the names must match the kernel's `tl.constexpr` parameters.
- `key=["n"]` names the arguments that identify a shape; the winner is remembered per distinct tuple.
- The [[grid]] is a function of `META`, the dict of the chosen config's values.
- The launch omits the constexpr sizes; [[autotune|Autotune]] fills them in.
- The first call for a key compiles every configuration; later calls reuse the winner.

## Your task

Write `matmul_tuned_kernel` and `matmul_tuned(out, a, b, M, N, K)` for `out = a @ b`. It is T11's tiled multiply with a list of configurations.

- Launch a 2D grid, one program per tile, and pass the six [[stride|strides]] in `a`, `b`, `out` order.
- Put at least four `triton.Config` entries on the [[kernel]], with `BLOCK_M`, `BLOCK_N`, `BLOCK_K`, `num_warps` and `num_stages`; the checker requires `key=["M", "N", "K"]`.
- `BLOCK_K` must be at least 8 for `tl.dot`; the [[mask|masks]] handle the 1 x 1 x 1 test.
- Tests use M×N×K = 1×1×1, 3×5×7, 100×70×50, 64×64×33, 300×500×65 and 1024×1024×1024. The last is timed.
- One test uses transposed views of `a` and `b`; another a column slice for `out`.
- Tolerance atol 3.3e-4, rtol 0. Every load and store needs a [[mask]], every masked load `other=`, and every `tl.dot` passes `input_precision="ieee"`.
- Tests are 50 points, memory 20, perf 30. Perf compares your time with the reference.
- The launch only computes the [[grid]] and passes strides; torch arithmetic fails. Import only `triton`, `torch` and `math`.
- The memory check cannot detect these: reads [[out of bounds|out-of-bounds]], overruns, writes beyond the [[guard zone]], or [[race condition|data races]].

## Common mistakes

- **Forgetting `input_precision="ieee"` in `tl.dot`** leaves the answer as [[TF32]]. The checker said "C: 1 of 1 values are wrong (max error 0.000442803). First: C[0] expected -0.742643 but got -0.7422".
- **A one-dimensional grid** leaves `tl.program_id(1)` always 0, so most of C is never written. The checker said "C: 111600 of 150000 values are wrong (max error 3.39615e+38). First: C[0][128] expected -3.83822 but got 3.39615e+38".
- **`out.copy_(torch.matmul(a, b))` after the kernel** is refused: "No torch operation computes the answer  (line 42: .copy_() is not allowed here.)".

:::details The same thing in CUDA
[CUDA Puzzle 16](#/puzzles/p16_matmul_tiled) is the same tiled multiply in CUDA, whose block size and [[thread]] count are fixed when the launch is written. CUDA has no built-in autotuner: a search over them is a separate timing program that you write. Triton puts the list on the kernel and keeps the winner for each key.
:::
