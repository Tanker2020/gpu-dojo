# Multi-language progress

## Phase T0: Triton spike

Status: done. Every question in plan section 7.1 has a measured answer. Recommendation: **GO** (see end). Test scripts and logs are in `/tmp/claude-0/-root-Cuda-Code/12b88584-4c28-4d6e-903b-6c97cb27ac0b/scratchpad/T0/` (q1.py ... q12.py, hang_k.py, env.sh). All numbers below were measured there on 2026-10-31; "estimate" is marked where it applies.

### Environment

| Item | Value |
|---|---|
| GPU / driver | RTX 4070 Ti SUPER (sm_89), driver 615.71.09 (CUDA UMD 13.4), shared with the desktop |
| Python | system 3.12.3, venv made with `--without-pip`, pip 26.2.2 from `pip.pyz` (fetched with urllib) |
| torch | **2.15.0+cu134** (newest torch; the cu134 index has only 2.15.0; cu132 and cu130 builds also exist as fallbacks) |
| triton | **3.9.0** |
| numpy | 2.5.4 |
| Location | `/root/Cuda_Code/toolchains/triton-venv` |
| Disk | venv **5.5 GB** (mostly torch + bundled nvidia-* wheels), plus 30 MB for Python headers (below), 25 MB scratch |
| Pins | `arena_engine/requirements-triton.txt` (full `pip freeze`, with the cu134 index lines) |
| Install time | about 2m50s (download dominated) |

Nothing was installed system-wide. `apt-get download` fetched two .deb files into scratch and `dpkg -x` unpacked them into the toolchains dir; nothing was installed.

**Prerequisite the plan did not know: `Python.h`.** Triton compiles a small C helper (`cuda_utils.so`, with `gcc`) on first use, and this machine has no `python3-dev` headers, so the first launch failed with `fatal error: Python.h: No such file or directory`. Fix without root: unpack `libpython3.12-dev` and `python3.12-dev` into `/root/Cuda_Code/toolchains/pyheaders` and set
`CPATH=/root/Cuda_Code/toolchains/pyheaders/usr/include:/root/Cuda_Code/toolchains/pyheaders/usr/include/python3.12`. gcc 13 is present and used. The app must set this CPATH (and `TRITON_CACHE_DIR`, `TRITON_DEFAULT_FP_FUSION=1`) in the child's environment. The detector should check that `Python.h` is reachable and say so if not. (`sudo apt install python3-dev` would also fix it system-wide, but I did not do that.)

Triton 3.9 prints a `UserWarning` about FP fusion on every process; `TRITON_DEFAULT_FP_FUSION=1` silences it (the warning is on stderr, so it would otherwise land in user output).

### Q1. Does a kernel run correctly on this GPU?

Yes. A masked vector add (n = 1,000,003, not a multiple of the block) matches `x + y`. 26 further feature kernels (Q8) check results against torch, 24 pass first time; the other 2 failures were mistakes in my tests (scalar pointer with a vector value), fixed and passing in `q8b.py`.

### Q2. Fresh process end to end

Whole child process, wall clock, 5 runs each (`q2_driver.py`). "Cold" = empty `TRITON_CACHE_DIR` (includes building `cuda_utils.so`). "Warm" = same kernel already in the cache.

| Kernel | Cache | Wall median | min-max | Breakdown (typical) |
|---|---|---|---|---|
| vector add | cold | **1.78 s** | 1.74-1.83 | import torch 0.68, import triton 0.04, CUDA init 0.11, first launch (compile) 0.61 |
| vector add | warm | **1.42 s** | 1.40-1.43 | same imports, first launch 0.27 |
| tiled matmul with `tl.dot` | cold | **1.97 s** | 1.95-1.98 | first launch 0.79 |
| tiled matmul with `tl.dot` | warm | **1.45 s** | 1.44-1.48 | first launch 0.27 |

Wall time is more than the sum of the parts (interpreter start and teardown, about 0.5 s). Max RSS was not measured (no `/usr/bin/time` here).

**Verdict: a fresh process per submission is acceptable for interactive use.** A submission costs about 2 s cold, which is a user-edited kernel every time; the warm figure matters only for re-running unchanged code. The plan's "no long-lived process" default stands. A test run with several test cases and 10 timing repeats happens inside the one process, so the 1.4 s startup is paid once per Run click. If the owner finds 2 s too slow later, the likely saving is importing less of torch (0.68 s), not a server. Autotune is the exception: `triton.autotune` over 9 configs took 1.19 s on first call on top of that (T12 needs a larger timeout, or few configs).

### Q3. Cache safety and isolation

- `TRITON_CACHE_DIR` is honoured: everything (kernel binaries, `cuda_utils.so`) went to the given directory and `~/.triton` was not created.
- One kernel entry is about 280 KB (cubin, ptx, llir, ttir, ttgir, json, source) including the 1 helper `.so`.
- Entries are keyed by source hash: two files defining a kernel with the same name but different bodies gave 1.0, then 2.0, then 1.0 again (no stale hit).
- 6 processes compiling the same kernel at the same time into one fresh cache all succeeded with correct results.
- Damage: a corrupted `.json` is silently rebuilt; a corrupted `.cubin` fails the run with `RuntimeError: Triton Error [CUDA]: device kernel image is invalid`. That only happens if something overwrites cache files, which user code could do (it runs with the owner's permissions).

**Recommendation:** keep a persistent cache under `workspace/` or a dedicated cache dir, one dir for the app (not per submission), and use a separate temp dir for tests (`TRITON_CACHE_DIR` is part of the env the runner builds). On any "device kernel image is invalid" error, delete the cache and retry once.

### Q4. Timing stability (compile excluded, `torch.cuda.Event` + `synchronize`, 10 runs)

Vector add, Triton vs a hand-written CUDA kernel (`q4.cu`, nvcc -O2, 1024 threads/block) timed the same way:

| Kernel | Triton median (min-max) | CUDA median (min-max) | Spread (max-min)/median |
|---|---|---|---|
| small, 65,536 floats, single launch | 15.0 us (3.1-23.6) | 2.8 us (2.0-4.0) | Triton 137% |
| small, 65,536, 200 back-to-back launches per measurement | **7.3 us/launch** (6.8-8.3) | not measured | 21% |
| large, 67,108,864 floats | **1291 us** (1271-1400) | **1276 us** (1267-1386) | Triton 10%, CUDA 9% |
| large, after 20 warm-up launches | 1294 us (1268-1402) | 1277 us (1257-1374) | 10% |
| torch `x + y`, large | 1298 us | n/a | |

Across 10 fresh processes, the large kernel's first three timings were all within 1289-1461 us (median about 1320). The small kernel's first measurement was an outlier in 3 of 10 processes (10.7, 11.2 and 20.5 us/launch vs a typical 7.5).

Findings:
- On a memory-bound large kernel Triton is within 1.2% of CUDA, so per-language tiers can use similar thresholds.
- A single small launch is dominated by Python launch overhead (about 7 us per launch in Triton vs about 3 us in CUDA), not by the kernel. Small-kernel puzzles must time many launches per measurement, or the tiers measure the launcher.
- Spread is about 10% for large and 20% or more for small, so tiers need generous margins and a median of several runs (as the CUDA harness already does).

### Q5. Effect of the desktop's GPU use

The desktop kept the GPU at 2-20% utilisation and used about 1.8-2.0 GB during all of this.
- The GPU idles at P3 / 210 MHz and jumps to P0 / 2640 MHz when work arrives. A first measurement right after launch can run before the clock rises: the 20 us outlier above. Warm up with a few hundred launches before timing small kernels.
- Large-kernel results were not visibly changed by the desktop: 1.27-1.40 ms across all runs. While I ran a 4096x4096 matmul loop as a second GPU user (my own process, stopped by PID afterwards), the large kernel median was 1295 us, within the idle range, because a memory-bound kernel was only briefly interleaved. The small kernel under that load reported 1.6 us/launch, which I cannot explain (it should not get faster); treat small-kernel timings as unreliable under contention.
- Not tested: heavy desktop GPU use such as video playback or games.

### Q6. Out-of-bounds, races, sanitizer

**Guard regions** (`q6.py`): a 1024-float tensor inside a larger buffer filled with canary 123.0 (4 MB each side), kernels without masks:

| Case | Result |
|---|---|
| Write 20 or 512 elements past the end (or 20 before the start) | **no error**; canary corrupted: caught by checking guards (20 or 512 words changed) |
| Write 1M elements past the end (stride beyond the first 4 MB) | no error; lands in the guard, caught |
| Write 3M elements past the end (beyond the guard) | no error, nothing in the guards changed: **missed**, it wrote some other memory |
| Write 300M elements away | `torch.AcceleratorError: CUDA error: an illegal memory access was encountered` (runtime error; process context is dead afterwards) |
| Read 20 to 2M elements past the end | **no error** and no change to memory: reads cannot be seen by canaries. Reading a poisoned guard (NaN canary) would show in the output only if the output depends on it |
| Read 300M or 1G elements away | illegal memory access, as above |

So a guard region catches near writes (within the guard size) just like the CUDA harness, misses far writes and all reads, and large strides crash the context (reported as a runtime error, which is reasonable).

**compute-sanitizer 2026.3.0 `--tool memcheck` on the Python process works**, takes about 2.5 s for a warm tiny kernel, and prints the kernel name, source line (`q6b.py:10`) and "391809 bytes after the nearest allocation of size 4096 bytes". But it only sees what the CUDA allocator sees:
- With the default torch caching allocator: **0 errors for every case**, including writes 100,000 elements past a 4 KB tensor (everything sits inside the allocator's 2 MB segments).
- With `PYTORCH_NO_CUDA_MEMORY_CACHING=1` (every tensor is its own `cudaMalloc`): a read and a write 100,000 elements past the end are caught (514 errors each, with line numbers). **Small overruns (20 elements past a 4 KB or a 16 MB tensor) are still not caught** because cudaMalloc rounds sizes up.
- `TRITON_INTERPRET=1` does not help: no error for small overruns, and a segfault (exit 139) for a large one, on both CUDA and CPU tensors.

**Verdict:** Memory Error is available only as "detected with guard regions for near writes, and illegal-address crashes for far accesses"; it is not reliable for reads or for small overruns. Per plan section 7.2, the UI should say "not fully checked in Triton". A usable design: guard canaries around every output buffer (catches near writes), plus the runtime-error verdict for illegal addresses, plus an optional memcheck run (`PYTORCH_NO_CUDA_MEMORY_CACHING=1`, about 2.5 s extra) used only to explain a failure, never to claim a clean result.

**Races** (`q6c.py`, non-atomic histogram of 1M ints into 16 bins): the racy kernel counted 32-60 items instead of 1,048,576 on every run (obviously wrong answer, run to run counts vary 48-60), the `tl.atomic_add` version was exactly right 5/5. compute-sanitizer `racecheck`, `synccheck` and `initcheck` all reported 0 hazards on the racy kernel (racecheck covers shared memory only; this race is on global memory). **Nothing detects the race; only the wrong answer does.** Race Detected cannot be a verdict in Triton. Races only show up as Wrong Answer, and the lesson should say so. Tests must use data that makes contention visible (few bins, many items).

### Q7. Hung kernel

`hang_k.py`: a kernel that spins forever on `tl.atomic_add(flag, 0)` while `flag == 0`. Launched through `runner._run([python, "hang_k.py"], 8)` with `PZ_WORKSPACE` set to scratch:

- `_run` returned after 8.1 s with `timed_out=True`, rc -1; the child printed "launching hang" and nothing else, so the kernel really was stuck.
- Afterwards: no matching process in `ps`, `nvidia-smi --query-compute-apps` empty, GPU memory back to the desktop baseline (1873 MiB vs 1987 before). The GPU did not need a reset.
- So `runner._run` (kill process group, own session) still cleans up a hung Triton kernel. Not tested: a hang while the display is under heavy load, or a hang under compute-sanitizer. The owner's `pz.py serve` (pid 174388) was untouched.

### Q8. Features (small kernels that check results)

All run in `q8.py` / `q8b.py`; PASS means results equal the torch reference.

| Feature | Result | Note |
|---|---|---|
| `tl.program_id`, `tl.arange`, `tl.num_programs` | PASS | |
| `tl.load` / `tl.store` mask, `other=` | PASS | masked store leaves the tail untouched |
| 2D grid, `r[:, None]` / `c[None, :]` broadcasting | PASS | transpose on 100x70 |
| `tl.dot` default | PASS but **TF32**: max error 2.4e-2 vs fp64 on 64x64 | the default for fp32 inputs is not full fp32 |
| `tl.dot(..., input_precision="ieee")` | PASS, error 9.5e-6 | use this, or tolerance about 5e-2 |
| `tl.cumsum`, `tl.associative_scan` | PASS | within one block only |
| `tl.atomic_add` int, float, `tl.atomic_max`, `tl.atomic_cas` exists | PASS | scalar pointer needs a scalar value (`tl.sum` first) |
| same-address vector atomic, 100 blocks x 128 | 12800 (exact) | contention works |
| `tl.sum`, `tl.max`, `tl.where`, `tl.exp`, `tl.rsqrt`, `-inf` padding | PASS | softmax, layer norm match torch |
| tiled matmul loop with ragged M,N,K | PASS (err 1.1e-5 with ieee) | |
| `tl.sqrt/abs/maximum/minimum/log/sigmoid/erf/floor/cos/sin`, `libdevice.tanh` | PASS | |
| `tl.static_range`, runtime `while`, `for` | PASS | |
| `tl.reshape`, `tl.trans`, `tl.flip`, `tl.sort`, `tl.histogram` | PASS | |
| `num_warps` 1,2,4,8,16 | PASS; registers per thread 165/85/46/34/26 | `handle.n_regs` is readable |
| `num_stages` 1-4 | PASS on a matmul | |
| `triton.autotune` (9 configs) | PASS; first call 1.19 s; `best_config` readable | |
| `tl.device_print` | works but prints one line per element per replica, 128 lines for a 4-element tensor; runs in the same stdout as the harness events | must be filtered/limited |
| `tl.device_assert` | silent unless `TRITON_DEBUG=1`; then prints "Assertion `too big` failed" per thread (and kills the context) | |
| `tl.static_print` | prints at compile time | |

T06 measured: vector add over 16M floats at BLOCK 32/64/128/256/1024/4096/16384 = 423/374/376/375/375/381/374 us (spread 13-18%). Block size barely matters for a memory-bound add, except at 32. T06's visual needs a kernel where the block size matters (e.g. a reduction or a 2D tile), not vector add.
T12 measured: 1024x1024 `tl.dot` (ieee) with warps 1/2/4/8 at stages 2: 153/97/100/116 us; stages 1/3/4 at 4 warps: 105/96/96 us; torch `a @ b` 106 us. Warps and stages change timings measurably (up to 1.6x), with 7-39% spread, so a timed lesson needs the median of several runs.

**Effects on the puzzle list:**
- **T10, T11, T16** (dot product, tiled matmul, attention): `tl.dot` on fp32 uses TF32 unless `input_precision="ieee"`. The checker must either use a tolerance of about 5e-2 (relative) or the lesson must teach `input_precision`. Recommended: teach it as part of T10 ("what the compiler does for you"); the starter code passes `input_precision="ieee"`.
- **T09** prefix sum: `tl.cumsum` works only within a block; combining blocks needs a second kernel or atomics, which is the lesson. Fine.
- **T13** histogram: works with `tl.atomic_add`; `tl.histogram` also exists and would trivialise it, so the static rule should forbid it. Race cannot be flagged (Q6): the wrong answer is the signal.
- **T12**: `num_warps`, `num_stages`, `autotune` all work; autotune needs about 1.2 s extra, so give that puzzle a longer time limit.
- **T14, T15**: fine (`-inf`, `tl.rsqrt`, `tl.exp`).
- **T01-T08**: no problems.
- Nothing from T01-T16 is missing.
- All kernels must live in a real file (`@triton.jit` on `exec`'d source fails with "@jit functions should be defined in a Python file"), so the harness must write the user code to a file and import it.

### Compile errors vs runtime errors (harness design)

Detectable separately, with readable messages (`q9.py`, files in `sub/`):
- Python syntax error: raised when importing the user file as `SyntaxError` with `.msg`, `.lineno`, `.text`. Example: `expected ':' at line 3: def k(x, BS: tl.constexpr)`.
- Triton compile error: raised **lazily at the first launch**, not at import or decoration, as `triton.compiler.errors.CompilationError`, whose `str()` is a short, readable excerpt with a caret:
  ```
  at 3:20:
      tl.store(x + i, y)
                      ^
  NameError('y is not defined')
  ```
  Others seen: `arange's range must be a power of 2`, `Cannot make_shape_compatible: incompatible dimensions at index 0: 16 and 8`. The "3:20" is line:column relative to the start of the kernel function, not the file, so the harness should add the function's first line (inspect gives it) to show file line numbers. No file paths appear in `str(e)`; they appear only in the traceback, which the harness should not print.
- Runtime errors: `torch.AcceleratorError: CUDA error: an illegal memory access was encountered`, and Python `TypeError: dynamic_func() missing 1 required positional argument: 'BS'` for a bad launch. Any exception that is not `CompilationError` or `SyntaxError` is a Runtime Error.
- Forcing a launch is the only way to find compile errors, so the harness needs a "compile" step: first launch on a tiny input, wrapped in `try/except CompilationError`, before the timed tests.

### Hard-problem kernels (for the A1 triage, short)

- No `__shared__` declaration, no `threadIdx`, no per-thread or per-warp API (`dir(tl)` has no `warp`, `shared`, `shfl`, `lane`, `thread`). The model is "a block of values per program"; the compiler picks shared memory itself (the in-block `tl.flip`, `tl.trans`, `tl.sort` and `tl.cumsum` all work).
- `tl.debug_barrier()` compiles (it is `__syncthreads`), but has little meaning without explicit shared memory.
- Warp shuffles are possible only via `tl.inline_asm_elementwise` with raw PTX: a `shfl.sync.bfly` (xor 16) test with `num_warps=1` produced the correct result. That is not teachable, so it should not be used in the bank.
- Present and usable: atomics (`add`, `max`, `cas`, `xchg`), `tl.sort`, `tl.topk`, `tl.gather`, `tl.histogram`, scans and reductions, `tl.dot`.
- Triage hint: problems about explicit shared-memory tiling, bank conflicts, warp-level primitives, thread-divergence tricks, occupancy, streams/host API are **not expressible** (mark "CUDA only"). Reductions, scans, softmax, matmul, histogram, stencil, sort, top-k and elementwise are expressible.

### GPU memory held by an idle torch process

A process that only did `import torch; torch.zeros(1, device="cuda")` holds **219 MiB** of GPU memory (CUDA context and kernels; the allocator itself holds 2 MiB). The first Triton kernel added nothing measurable. A 256 MB tensor, freed, stays cached by torch: usage was +477 MiB total until the process exits (reserved 258 MiB). All of it is released when the child process exits (checked: back to the 1.8-1.9 GB desktop baseline). With a process per submission, nothing lingers.

### Verdict design consequences for section 7.2

1. Compile Error = `SyntaxError` at import, or `CompilationError` on a forced first launch. Clean messages need no path scrubbing beyond not printing tracebacks; add the function's line offset to the relative "line:col".
2. Runtime Error = any other exception, including `AcceleratorError: illegal memory access`. After one, the CUDA context is dead, so no further tests can run in that process (same as the CUDA harness).
3. **Memory Error**: not available as a reliable verdict. Offer "Memory Error (partial)": guard canaries around outputs catch near writes; far accesses become Runtime Errors; reads and small overruns are not caught. UI wording: "out-of-bounds reads were not checked in Triton". Optional memcheck re-run (`PYTORCH_NO_CUDA_MEMORY_CACHING=1`, 2.5 s) only to explain failures.
4. **Race Detected**: not available (racecheck/synccheck/initcheck report nothing for global-memory races). Races surface only as Wrong Answer.
5. Time Limit works through `runner._run` as is.
6. Timing: use `torch.cuda.Event`, warm up, take the median of several runs, time many launches for small kernels. Allow about 20% tier margin.
7. Process-per-submission, about 2 s cold. Per-app persistent `TRITON_CACHE_DIR`, a different one for tests; retry once after a cache-corruption error.
8. Child env: `PZ_TRITON_PYTHON`, `CPATH` (headers), `TRITON_CACHE_DIR`, `TRITON_DEFAULT_FP_FUSION=1`; add `TRITON_DEBUG=1` only if `device_assert` is taught.
9. Output: `tl.device_print` and warnings share stdout/stderr with the `@@PZ` events, and `device_print` is noisy; keep the event protocol on a line-start prefix (already so) and cap output.
10. Static AST rules: forbid `tl.histogram` in T13 and `tl.dot` in the "loops" part of T10, besides the plan's torch rules.

### Proposed changes to MULTILANG_PLAN.md (for the orchestrator to apply)

1. Section 7.1 "Known so far": add that Python headers are missing and that `python3-dev` (or the unpacked headers via `CPATH`) is required. The detector should check for `Python.h` and a C compiler.
2. Section 7.1: record the chosen versions (torch 2.15.0+cu134, triton 3.9.0) and the 5.5 GB size.
3. Section 7.2: replace "Memory Error and Race Detected are available only if the spike shows a reliable way" with the findings: Race Detected is not available; Memory Error is partial (near writes only via canaries). Make the UI state this per Q6.
4. Section 7.2: add the compile-step (forced first launch) and the line-offset note; add that tests/runs use separate Triton cache dirs.
5. Section 7.3 T10/T11/T16: add the TF32 default and `input_precision="ieee"`; T06: vector add is a bad block-size demo (flat except at 32), choose another kernel; T12: allow extra time for autotune; T13: forbid `tl.histogram`; T09: note `tl.cumsum` is per block.
6. Section 8 / A1: add the triage hint above (shared-memory, warp-level and thread-level problems are "CUDA only").
7. Section 11 (risks): the harness cannot detect global-memory races or in-allocator overruns; the GPU is shared with the desktop and idles at 210 MHz, so timing needs warm-up.

### Open issues

- Heavy desktop GPU use (video, games) was not tested; the "1.6 us/launch under load" result is unexplained.
- A hang under compute-sanitizer, and a hang with the GPU also busy, were not tested.
- Max memory (RSS) of the child process was not measured.
- `TRITON_DEFAULT_FP_FUSION` default changes in Triton 3.10; the pinned 3.9.0 is unaffected.
- Peak disk is 5.5 GB for the venv; a CPU-only torch is not an option because the check needs `torch.cuda`; no smaller build was tried.
- The app is untouched; the only project code-tree file added is `arena_engine/requirements-triton.txt`. The owner's `workspace/` was not touched.

### Recommendation: **GO** for Triton on this GPU

Triton 3.9.0 with torch 2.15.0+cu134 runs reliably on the RTX 4070 Ti SUPER: kernels are correct, all 16 puzzles' features exist, a fresh process costs about 2 s cold, large-kernel timings are within 1.2% of CUDA, compile and runtime errors are separable with readable messages, and `runner._run` cleans up a hung kernel completely. The limits (no Race Detected, only partial Memory Error, TF32 default in `tl.dot`) are manageable by design and are listed above.

## Phase E1: Tracks and system detector

Status: done. Measured on 2026-10-31 on this machine (RTX 4070 Ti SUPER, Linux x86_64). macOS and the Metal probe are **not tested** (see "Untested").

### What was built

- **Tracks.** New `checker/tracks.py`: a track table with directory, language, extension and runner. `puzzles/` is still the CUDA track and nothing moved. Empty `puzzles_triton/` and `puzzles_metal/` exist; an empty or missing track directory lists as no puzzles, and the UI shows "Coming soon". No Triton or Metal puzzles, harness, lessons or runner were added.
- **Saved files.** CUDA: `workspace/<id>.cu` and the plain top-level keys of `progress.json`, unchanged. Other tracks: `workspace/<track>/<id>.<ext>` and progress keys `<track>/<id>` in the same `progress.json` (CUDA reads skip keys containing `/`, so the two never mix). Tested against a scratch workspace with an old-format `progress.json` and a saved `p01_map.cu`: both load through the old and the new paths (`tests/test_tracks_api.py`), and a browser Run on that workspace recorded progress without disturbing the old entry.
- **Runner split (small).** `runner.check(pid, code, run_sanitizers, record, track="cuda")` now looks up `RUNNERS[track runner]`; the old body is `check_cuda(meta, code, ...)` with its logic unchanged. `list_puzzles`, `get_puzzle`, `workspace_file`, `load_code`, `save_code`, `reset_code`, `load_progress`, `record_progress` take an optional `track` (default CUDA); added `starter_file`, `solution_file`. `_run` and `_kill_group` are untouched. CUDA results gain `track` and `language` fields.
- **System detector.** `checker/system.py`. Real commands with short timeouts (nvcc, nvidia-smi, compute-sanitizer 10 s each; the Triton probe 90 s for a cold `import torch`; Metal: xcrun, system_profiler). Triton probe runs the T0 environment (`PZ_TRITON_PYTHON`, default `<repo>/../../toolchains/triton-venv/bin/python`; `CPATH` from `PZ_TRITON_CPATH` or `toolchains/pyheaders`; `TRITON_DEFAULT_FP_FUSION=1`; `TRITON_CACHE_DIR`) with `import torch; torch.cuda.is_available()` and `import triton`, then checks gcc and `Python.h`. All probes take an injectable `Env` (run, which, exists, environ, system, machine). Each returns `can_run`, a one-line `reason`, a `fix`, the device and details. Probes run in one thread per language started by `serve()`; `GET /api/system` returns the cache at once, with `state: "checking"` for a language still being probed. A blocked Run re-probes that one language before refusing, so a stale "no" cannot block a machine that works. Measured here: all three probes finish in about 1.0 s total (Triton is the slow one, from `import torch`).
- **Landing page and tracks UI.** Four cards (CUDA marked "Start here", Triton, Metal, practice bank), the panel "What this machine can run" with reason and fix and a "Check again" button, `#/learn/triton` and `#/learn/metal` (a `#/learn/<track>/<id>` page works for any track with puzzles), nav links, disabled Run/Submit with the reason in a banner above the editor on CUDA puzzles, Triton/Metal puzzles and arena problems (lessons and editing keep working), a "Runnable here" filter in the arena list, language and device in every result header. New strings are in `web/config.js` (`APP.tracks`, `APP.system`, ...); new file `web/system.js`. The "GPU Arena" rename was not applied (phase Z).
- **Editor modes.** `createEditor(host, initial, handlers, mode)` plus `setMode`; `editor_mode` comes from the API (`python` for Triton, C++ mode for CUDA and Metal) and the arena language switch calls `setMode`. CodeMirror's python mode is loaded from cdnjs next to the clike mode. The static highlighter in `markdown.js` is now `highlightWith` plus `highlightCuda`, `highlightPython` and `highlightMetal`, behind `highlightCode(code, lang)`. Without CodeMirror (offline) the editor is still the plain textarea with no highlighting, as before.
- **Portability.** The server and `pz.py` import and start with no nvcc, no nvidia-smi and no GPU. The unknown-GPU case no longer shows the string "unknown" in the top bar. `workspace_file` is shown as an absolute path when `PZ_WORKSPACE` lies outside the project (before, that raised an error). `pz.py check/verify/arena run|submit` print the reason and exit 1 when the language cannot run. `pz.py doctor [--json]` prints the detector result.
- **API.** New: `GET /api/system[?refresh=1]`, `GET /api/tracks`, `GET /api/track/<track>/puzzles`, `GET /api/track/<track>/puzzle/<id>[/solution]`, `POST /api/track/<track>/puzzle/<id>/{save,reset,run}`. Every old path (`/api/puzzles`, `/api/puzzle/...`) is the CUDA track with the same responses (a test compares old and new byte for byte). Run on a language that cannot run returns 409 `{error, fix, can_run: false, language}`; a track with no runner yet returns 501. Arena `run`, `submit` and `benchmark` return 409 with the reason too. Puzzle payloads gain `track`, `language`, `ext`, `editor_mode`.
- **Docs.** README: "What can this machine run? (`pz.py doctor`)" and layout lines.

### Tests (stdlib `unittest`, `python3 -m unittest discover -s tests`)

- `tests/test_system.py`: 27 tests with injected command results: simulated Linux+NVIDIA (everything but Metal runs; device name comes from nvidia-smi), Mac (Metal runs, CUDA and Triton do not; Intel Mac, no Xcode, no compiler, no Metal device; no Linux-only command is run), nothing available (every language has a reason and a fix, no command run), nvcc without driver, nvidia-smi listing no GPU, timeouts, a crashing probe, and the Triton sub-cases: missing venv, missing `Python.h`, `Python.h` beside the interpreter's own include dir, CUDA unavailable, `import torch` failing, `import torch` timing out, `import triton` failing, gcc missing, the environment settings and defaults; plus snapshot/refresh/require behaviour.
- `tests/test_tracks_api.py`: 12 tests against real server subprocesses with scratch workspaces: old vs new paths equal, old response shape, old-format workspace and progress load, saves keep CUDA paths, track listing and empty tracks, unknown track, saved path and progress prefix of a scratch Triton catalogue, progress keys not leaking between tracks, `/api/system`, and a "bare machine" server (PATH without nvcc or nvidia-smi, `CUDA_HOME` bogus) whose pages load, `/api/gpu` says unknown, and CUDA/Triton/arena Run and Submit return 409 with the reason.
- Result after the last edit: **39 tests, OK** (about 1.4 s).

### Browser check (after the last edit; headless Chrome, server port 8138, devtools 9346; no JS errors in any run)

Normal server: landing, CUDA puzzle `p01_map` with a real Run (100/100, Tests 70/70, Sanitizer 30/30, "CUDA C++ · Ran on <GPU>"), arena `vector-add` Submit **Accepted** (6/6, Gold), empty Triton track ("Coming soon"), "Runnable here" filter (120 of 120). Bare server (PATH without nvcc and nvidia-smi, scratch Triton puzzle): landing panel lists CUDA, Triton and Metal as "can't run" with reasons and fixes; CUDA puzzle page and arena problem have both buttons disabled with the reason, lesson visible, editing autosaved; "Runnable here" shows 0 of 120; the scratch Triton puzzle shows Python highlighting (keywords, comment, string) and a disabled Run with the reason. All at 1280 px and 360 px, no horizontal scroll (the top bar needed a fix at 360: the brand text hides below 420 px). Screenshots: `/tmp/claude-0/-root-Cuda-Code/12b88584-4c28-4d6e-903b-6c97cb27ac0b/scratchpad/E1/shots/` (`01_landing_1280.png`, `01_landing_1280_b.png`, `02_triton_empty_1280.png`, `10_bare_landing_1280.png`, `11_bare_p01_1280.png`, `12_bare_arena_problem_1280.png`, `13_bare_arena_runnable_1280.png`, `14_bare_triton_1280.png`, `15_bare_triton_puzzle_1280.png`, `20_bare_*_360.png`, `30_normal_landing_{1280,360}.png`, `31_normal_triton_empty_{1280,360}.png`, `32_normal_p01_run_{1280,360}.png`, `33_normal_arena_accepted_{1280,360}.png`).

### Verification

- `python3 pz.py verify`: **23/23 OK, exit 0** (3m23s).
- `python3 pz.py arena verify` (full): **120/120 OK, 0 BAD, exit 0** (29m26s). Output had the known "non-heavy test ... (sanitizers will be slow)" warnings.
- Both ran with `PZ_WORKSPACE` in the scratch directory. Nothing of mine is still running; the owner's server (pid 174388) was never touched.

### Deviations from the plan

- Runner split: a `RUNNERS` registry keyed by the track's runner, with `check_cuda` as its only member, instead of moving the CUDA code behind the `build/run/sanitize` dict of `arena_engine/languages.py`. That keeps CUDA behaviour byte-identical; T1 can register the Triton runner (and add Triton to `languages.py` in A1).
- New-track progress is stored in the same `progress.json` under `<track>/<id>` keys, not in a separate file.
- Two env overrides for tests: `PZ_PUZZLES_<TRACK>` selects a puzzle directory (used with a scratch Triton catalogue).
- Triton and Metal puzzle UI/API exist but were exercised only with a scratch puzzle (no real Triton or Metal puzzle exists yet).
- The Triton card on the landing page says "Runs on this machine" while the track is still empty; it means the language works, not that puzzles exist.

### Untested / open issues

- **macOS is untested.** Reviewed by reading: no `/proc` or Linux-only call at import, `os.killpg`/`start_new_session` are POSIX, the Metal probe is never run on Linux except to report the platform, and tests simulate a Mac with injected results (so the parsing of `xcrun -sdk macosx --find metal` and `system_profiler SPDisplaysDataType` output is unverified against the real tools: the "Chipset Model:" and "Metal" substring checks are guesses from memory of that output). Not tested on a Mac: server start, `pz.py doctor`, the page, the real Metal probe.
- The Triton probe's real run was exercised on this machine (CAN RUN, torch 2.15.0+cu134, triton 3.9.0), but "CUDA unavailable" and "missing Python.h" were tested only with injected results, not by breaking the real environment.
- Tracks other than CUDA have no runner: Run on them returns 501 ("runner not built yet") or 409; the Triton runner is phase T1.
- A cached "can run" answer is trusted by `require()` without re-probing, so a GPU that disappears mid-session shows up as a failed run, not as a disabled button, until "Check again".
- The check and cross glyphs in the panels render as boxes in this headless Chrome (missing font); the words next to them carry the meaning. The same glyphs were already used elsewhere in the app.
- Textarea fallback (offline) has no syntax highlighting for any language, as before.
- The project `workspace/` appeared with `p01_map.cu` and `progress.json` during this phase (timestamps 23:02 to 23:03, one real p01 attempt): it was not written by my runs (all used `PZ_WORKSPACE`), and I did not touch it.

## Phase V1: Visual kit and pilot lessons

All numbers below were measured or run on this machine (RTX 4070 Ti SUPER, driver 615.71.09, nvcc 13.4, 2026-10-31/11-01). The GPU showed 100% utilisation from other work during some runs, which shows up as run-to-run spread, mostly in L2 latency.

### Built

- **Docs:** `docs/TEACHING_GUIDE.md` (rules, before/after, lesson shape, how to author each visual, `data.json`, glossary, checks). `learning/glossary.json`: 33 terms, one sentence each. In lessons `[[term]]` / `[[term|shown]]` becomes a hover, focus and tap definition (Tab, Enter or Space opens it, Escape closes it); `web/viz/glossary.js`, served by new `GET /api/glossary`.
- **Visual kit** `web/viz/` (`core.js`, `thread_grid.js`, `step_kernel.js`, `memory_path.js`, `tile_walk.js`, `race.js`, `chart_measured.js`, `glossary.js`, `demo.js`, `viz.css`), a ` ```viz ` block in `markdown.js`, and `#/viz-demo` (all components, a language switch cuda/triton/metal, and three deliberately broken blocks). A component that fails shows its message and the lesson goes on. `scan-tree` and `warp-lanes` are deferred (no pilot lesson needs them).
- **Markdown additions:** `:::details Title ... :::` (collapsed Going deeper), `{{path : digits}}` (a value computed from the lesson's `data.json`, with a tooltip; only active on puzzle pages), `[[term]]`.
- **Lesson data:** each puzzle directory may hold `data.json` (`measurements`, each with what, unit, machine, date, method, source). The puzzle API gains `lesson_data`. Measuring scripts: `learning/measure/{latency.cu,nobarrier.cu,matmul.cu,cache_model.py,measure.py}`; `python3 learning/measure/measure.py` rewrites the three `data.json` files.
- **Vendored CodeMirror 5.65.16** in `web/vendor/codemirror/` (core JS and CSS, `mode/clike`, `mode/python`, `addon/edit/matchbrackets`, MIT `LICENSE`), downloaded from the same cdnjs URLs with `urllib`. `index.html` no longer loads anything from the network. The server serves them as `text/javascript` and `text/css`; `LICENSE` is now `text/plain`.
- **Light theme + toggle** (deviation, see below): `data-theme="light"` variable set in `style.css`, a toggle button in the top bar, remembered in localStorage. Dark stays the default. Hardcoded dark colours in `style.css` and `arena.css` became variables.
- **`pz.py lint-lessons [--track t] [--compile] [id ...]`** (`checker/lint.py`): prose word limit 600 (Going deeper 300), banned words, long sentences and long paragraphs (warnings), the six required sections in order, at least one visual, valid visual JSON and types and data keys, glossary first-use rule, `{{}}` paths resolve, no typed performance numbers (ms, ns, cycles, %, x faster...), two or three common mistakes, and with `--compile` every ` ```cuda compile ` block is compiled with nvcc. A lesson is at the new standard when `meta.json` has `"standard": 2`; only those can fail. All 23 lessons are reported.
- **Tests:** `tests/test_lint.py` (13 tests: lint rules on temp lessons, the pilots pass, glossary, stored cache simulation equals the model, measurements carry what/where/when) and `tests/browser_lessons.py`.

### Components

| Component | State |
|---|---|
| `thread-grid` | Done. Used by p01. Sliders, hatched out-of-range threads, `highlight` expression, arrow keys move the selection, labels per language. |
| `step-kernel` | Done. Used by p08. Play, step, back, reset, line highlight, changed cells outlined, per-language code. |
| `memory-path` | Done. Used by p08. Times come only from a measurement. Two or more scenarios. |
| `tile-walk` | Done. Used by p16. Labelled "Simulated" with parameters; both kernels advance through the same share of work so totals are comparable; counters equal `cache_model.py` for 5 cache sizes (checked in the browser test). |
| `race` | Done. Used by p08 and p16. You pick the thread order; barrier on/off; lost update and missing barrier both work. Step runs a random thread; Back undoes. |
| `chart-measured` | Done. Used by p16 (and in the demo for p08 latency). Caption always names GPU, date and method. |
| `scan-tree`, `warp-lanes` | Not built (deferred to the phase that needs them). |

### Measured numbers used in the lessons (stored in `puzzles/*/data.json`)

- **p01:** device query: 1024 threads per block, 66 SMs, warp 32 (only the 1024 is shown).
- **p08:** load latency, dependent-load chain, median of 5 runs: shared 9.5 ns (26.5 cycles), L1 20.1 ns, L2 238.6 ns (spread 135 to 248 across runs), global 256.3 ns. Global is about 27 times shared. `__syncthreads()`: 17.1 cycles with 8 threads, 24.3 with 256. Reversal without the barrier: 0 wrong of 52.4 M values at 8 threads per block, 45.74 percent wrong at 256, 48.18 percent at 1024; with the barrier 0 wrong. `compute-sanitizer` on the barrier-less solution: tests pass 70/70 and racecheck reports 8 hazards (290 warnings). Barrier skipped by one thread: that thread's output was 0 in 1023 of 1024 blocks.
- **p16:** at 1024^3, median of 3 program runs: naive 0.828 ms, tiled 0.631 ms (ratio 1.31); naive with L1 caching of loads off (`-Xptxas -dlcm=cg`) 2.308 ms (3.66x tiled); tiled with L1 off 0.630 ms. Ratio over sizes 256, 512, 1024, 2048: 1.23, 1.29, 1.31, 1.32 (L1 off: 2.80, 3.62, 3.66, 3.57). Nsight Compute: global load instructions 67.1 M (naive) vs 4.19 M (tiled), 16 times fewer; L1 sector hit rate 87.6 percent (naive) vs 2.8 percent (tiled); sectors requested from L2 16.57 M vs 16.31 M (about equal). `pz.py verify` agrees: naive silver, ratio 1.30x. The lesson says plainly that tiling is a modest gain here because the L1 cache already does most of the sharing, and that the load-instruction count is what changes.
- **p16 cache simulation (labelled simulated):** 8x8 matrices, 4x4 tiles, 4 floats per line, fully associative LRU. Requests 1024 (naive) vs 256 (tiled). Misses with 4 lines: 160 vs 64; with 8 lines: 64 vs 64.

### Lessons

| Lesson | Words before (prose / whole file) | After (prose / whole file incl. visual JSON and code) | Lint | Compiles |
|---|---|---|---|---|
| p01 Map | 689 / 906 | 450 / 613 | ok | 1 block |
| p08 Shared Reverse | 976 / 1376 | 570 / 1275 | ok | 2 blocks |
| p16 Tiled Matrix Multiply | 845 / 1084 | 594 / 1002 | ok | 1 block |

Puzzle task, signatures, starter, solution, `test.cu`, naive.cu and ids are unchanged; only `lesson.md`, `meta.json` (`"standard": 2`) and the new `data.json` changed. Claims were run: p01 wrong-index and write-to-const mistakes (output and compile error quoted), p08 barrier-less and divergent-barrier variants through `pz.py check`, a 256-thread barrier-less program, p16 numbers above.

### Cold-reader test

Ran: three fresh Sonnet subagents, one per lesson, each given only the lesson file and the starter, no other file. All three solved their puzzle on the first attempt: p01 100/100, p08 100/100 (sanitizer clean), p16 100/100 (gold timing). Each reported small friction, which I fixed: p01 "can only read device memory" now "access", and a sentence that no bounds check is needed; p08 warp now defined before its first use, `t` vs `i` explained in the code comment, the guard being unneeded here is stated, the "0" outcome worded; p16 the skeleton now shows `acc` and the load indices, the edge rule says to check A and B against their own bounds, and the simulated "quarter of the requests" is separated from the real "16 times fewer". Limitation: the readers could not see the interactive visuals (they got the JSON), so the pictures themselves were not tested by a cold reader. The owner's review of the three lessons in the app covers that.

### Verification (after the last edit, in order)

1. `python3 -m unittest discover -s tests`: **51 tests, OK**.
2. `python3 pz.py lint-lessons --compile`: 23 lessons reported, 3 at standard 2, **0 failing**, exit 0.
3. `python3 tests/browser_lessons.py --port 8139 --cdp-port 9347`: **749 checks, 0 failed**, 217 screenshots. Pages: p01, p08, p16 lessons and `#/viz-demo` at 1280 and 360 px, dark and light; reduced-motion run at 1280 dark. It found and I fixed one real overflow (tile-walk controls at 360 px). One earlier version of the tile-walk compared the kernels at equal request counts, which misled; it now advances both through the same share of work.
4. `python3 pz.py verify`: **23/23 OK, exit 0**. p16 naive: silver, 1.30x.

Arena code was not changed, so no arena verify was run. `server.py` gained only the glossary route, `lesson_data` and the LICENSE content type.

### Deviations and open issues

- **Light theme and a toggle were added**, which the plan did not list: the app had only a dark theme, and the visual kit and test must work "in both themes". The editor and results panes use the same variables, so they follow the theme; CodeMirror's own colours are mapped through the variables as far as the existing theme file allows. Please check the light theme on the editor and the results pane (I only checked the lesson column and the visuals).
- A lesson's first use of a term may be a bold definition (new term) or a `[[term]]` link (term from an earlier lesson); the plan's wording said "define it", so I allowed a link as the definition for earlier terms. The goal sentence at the top is exempt.
- `{{...}}` values and the hover glossary only work on puzzle pages (the arena markdown is untouched).
- The latency of the L2 cache varied between 135 and 248 ns across runs (shared GPU); the chart and memory-path say so with the spread. Everything else was stable within a few percent.
- DRAM byte counts from Nsight were noisy and are not used in any lesson.
- The glyphs on the buttons (reset, play, step) render as boxes in this headless Chrome for lack of a font; the words beside them carry the meaning. Real browsers should show them.
- `step-kernel` code lines wider than the box scroll sideways inside the code box, not the page.
- Not done: `scan-tree`, `warp-lanes`; a `#/glossary` page; a cold-reader run that includes the pictures.

### Phase V1 review fixes (orchestrator review, 2026-11-01)

1. **Unreadable selected value in `thread-grid`.** Cause: `.tg-cell { background }` came later in the file than `.vz-hit` with the same specificity, so the selected cell got dark ink on a dark panel. Fixed (`.tg-cell.vz-hit`), both themes. New in `tests/browser_lessons.py`: every text node inside every visual is checked for contrast of at least 4.5:1 against its real background (alpha layers composited, opacity applied; disabled controls exempt), in every state the test reaches (start, selected, stepped to the end, each race order, barrier off, tile-walk end, second memory-path scenario), both themes, both widths: 7300 elements checked in the final run. I confirmed the check catches the old bug (it reports 1.17:1 on the injected old style). It also found and I fixed: light-theme thread labels (3.5:1), code line numbers (3.1:1 dark, 4.4:1 light), cell indexes on changed cells (4.48), memory-path notes on the highlighted level (4.39), and made the light `--muted` and `--code-dim` darker.
2. **`step-kernel` clipped code.** The lesson column is about 420 px wide even on a 1280 px screen, so the code panel was scrolling. The visuals now use CSS container queries (the width of the visual, not the viewport): `step-kernel` stacks the code above the values under 640 px, `tile-walk` stacks its two panels under 700 px, the chart label stacks under 520 px. Code lines wrap instead of scrolling. Browser test: no `.sk-code` scrolls sideways and nothing inside any visual is clipped sideways (every element with overflow set is checked), at 1280 and 360 px, in all pilot lessons and the demo. This found one more: the `tile-walk` "miss" text in a small matrix cell; the cell now shows H or M with a key above it.
3. **Voice and machine claims.** "I measured", "this machine", "this GPU" and "when I" are removed from the three lessons. Text now says, for example, "Measured on the NVIDIA GeForce RTX 4070 Ti SUPER", with the name filled in from `data.json` by `{{latency.machine.gpu}}` (a single path to text now works in `{{ }}`). Rule added to `docs/TEACHING_GUIDE.md`; `lint-lessons` rejects those phrases in standard-2 lessons (test in `tests/test_lint.py` run: 51 tests OK).
4. **L2 latency.** The old figure (about 187 to 239 ns, against DRAM 245 to 256 ns) was not trustworthy. Findings from `learning/measure/l2probe.cu`, run alone on an otherwise idle desktop, after a 1-second busy kernel to bring the GPU to working clocks, 5 rounds of 7 launches each:
   - Random line-sized chain, `ld.cg` (skips L1): 64 KB 102.4 ns, 1 MB 103 ns, 4 MB 102.5 ns, every round within 2 percent of the others (286 to 290 cycles). Sequential chain: 102.3 ns. `ld.cv`: 102.2 ns. All the same, so the skip-L1 path and the access order do not change the L2 time.
   - Bigger sets: 16 MB 141 ns; 32 MB 236 ns; 64 MB 239 ns; 256 MB 240 ns. So a random chain over 32 MB already costs the DRAM time although the L2 is 48 MB, a capacity effect that I did not chase further (it is not used in the lesson).
   - An earlier probe run (first launches after idle, with a browser test running at the same time, see below) gave the same configs anywhere from 109 to 510 ns for 4 MB, with a minimum equal to the stable value. Its sequential chains were stable at 99.4 ns (277 cycles) up to 32 MB, which I cannot reconcile with the later 235 ns at 32 MB; I did not resolve that difference, and it only concerns sets larger than the 4 MB used.
   - Explanation of the old bad number, as far as I can show it: the old program measured right after the GPU had idled at 225 MHz without warm-up, one element per random 4-byte slot, while other work was on the GPU (nvidia-smi showed 100 percent utilisation during some earlier runs, 36 percent from the desktop when idle), so single runs landed anywhere from the L2 time up to the DRAM time. What I could not prove is which of these (clock ramp, other GPU users, my own concurrent processes) contributed how much.
   - What I changed: `latency.cu` now warms the GPU, uses one slot per 128-byte line (4 MB for L2, 256 MB for DRAM), and `measure.py` runs the program 5 times, marks a level `"reliable": false` if its 5 values differ by more than 15 percent, and retries up to 3 times. `memory-path` and `chart-measured` show "not reliably measured" for such a level and no bar (tested in the browser script with a flagged copy of the real data). Result stored now: shared 9.6 ns (27 cycles), L1 19.0 ns, L2 110.7 ns (107.4 to 111.1), DRAM 245.0 ns (239.3 to 245.2), all reliable. The stored L2 value (107 to 111 ns) is about 8 percent above the probe's 102 ns; that gap between two programs is not explained and is written in the data's method text. The method was not tuned toward an expected number: every configuration tried is listed above.
   - The earlier entry in this file giving L2 238.6 ns is superseded by 110.7 ns.

Final verification after the last edit, in order: unit tests 51 OK; `lint-lessons --compile` 23 lessons, 3 at standard 2, 0 failing; `tests/browser_lessons.py` 1140 checks, 0 failed, 217 screenshots; `pz.py verify` 23/23 OK, exit 0 (p16 naive silver 1.30x). Arena code not changed (no arena verify).

## Owner review of the V1 pilot (2026-11-01)

The owner approved the style and the visuals of p01, p08 and p16. Lessons may link a term an earlier lesson defined to the glossary instead of defining it again: lessons are for structured learning, read in order.

## Phase V2 batch 1 (p02, p03, p04, p05, p06, p07, p09)

All numbers were measured on the NVIDIA GeForce RTX 4070 Ti SUPER (driver 615.71.09, nvcc 13.4) on 2026-11-01 with `python3 learning/measure/measure_v2a.py` (new; sources `indexing.cu`, `pool.cu`). The GPU is woken first, each value is the median of 15 samples, the program runs 5 times, values that differ by more than 15 percent between runs are flagged unreliable and the set is retried. One earlier run had unreliable p06 values (the GPU was busy with something else); a rerun was stable and is the stored one. No measurement ran while a browser test ran.

### Lessons

| Lesson | Visual | Teaches | Prose words before / after | Cold reader |
|---|---|---|---|---|
| p02 Zip | `thread-grid` with a second input row; `chart-measured` | thread i touches position i of three arrays; memory-bound: 256 extra multiply-adds per element left the time unchanged (1.35 ms at 2^26 floats, 596 GB/s of a 672 GB/s theoretical peak); 1024 extra raised it to 3.34 ms | 623 / 448 | solved 100/100, 1 run |
| p03 Guards | `thread-grid` with a guard switch and a "memory after the array" row; chart | spare threads write past the end when the guard is off; guard costs nothing measurable (0.924 vs 0.925 ms). The sanitizer and checker texts quoted are real runs | 705 / 422 | 100/100, 1 run |
| p04 Map 2D | new `grid-2d` (code variants); chart | x is the column; row-major index; guarding one direction; x as row is 1.55 times slower on 8192 x 8192 (377 vs 583 GB/s); swapping x and y passes the tests (run) | 555 / 488 | 100/100, 1 run |
| p05 Broadcast | `grid-2d` broadcast mode; chart | each a value is read by size threads; the repeated reads cost 6 percent over a write-only kernel; L1 hit rate of loads 93 percent (ncu) | 515 / 429 | 100/100, 1 run |
| p06 Blocks | `thread-grid` with sliders; chart | global index, rounding up; at 2^20 elements 32 threads per block took 4.0 times as long as 256 (resident threads per SM 768 vs 1536, occupancy API); at 2^24 elements 64 to 1024 were equal within 1.5 percent | 608 / 479 | 100/100, 1 run |
| p07 Blocks 2D | `grid-2d` with sliders and 4 code variants; chart | grid x from columns; wrong width / swapped x,y / row-only guard show unwritten and doubly written cells; block shape: 1x256 took 4.1 times as long as 32x8 | 554 / 478 | 100/100, 1 run |
| p09 Pooling | `step-kernel` (block 1, tile plus halo); chart | halo; at 256 threads the tile and the global-only version both took 0.93 ms (tile 2.7 times fewer load instructions, L1 already hit 71 percent); at the puzzle's 8 threads per block both are about 4.4 to 4.7 times slower | 596 / 573 | 100/100, 1 run |

Whole-file words after: 672, 634, 719, 661, 732, 782, 1113 (before: 775, 907, 827, 744, 842, 805, 926). Mistakes quoted in each lesson were run through `pz.py check` and the messages copied. Claims removed because unsupported: "SM hardware's mood / scales for free", "typical 128 or 256" (now measured), "40 TFLOP/s vs 670 GB/s" (replaced by the measurement), Thrust/PyTorch-are-this-kernel, the old made-up sanitizer addresses, "the test a has distinct values so mistakes show up" (p04 swap passes). NumPy and PyTorch broadcast stride 0 was checked (NumPy 2.5.4, torch 2.15.0).

Cold readers (7 fresh Sonnet subagents, lesson text with numbers filled in, starter and glossary only, own PZ_WORKSPACE): all solved on the first check. Fixes made from reports: p02 float size and what `threadIdx.x` is, the "factor of 0.99" wording; p06 "17 million" now 16.8 and memory-bound linked; p07 "four lines"; p09 barrier mistake wording; "memory after `out`" now says the harness puts a known pattern there. Not fixed: the readers could not see the pictures; two found the code skeleton close to the answer (kept, as in p16); the per-test point split (30/30/40) is not stated.

### Kit changes

- New component `grid-2d` (`web/viz/grid_2d.js`): 2D grid of 2D blocks over a matrix; threads show their memory index; sliders; `variants` (correct, flat-rows, swap-xy, guard-col, guard-row) with a memory strip that counts writes per cell; `mode: "broadcast"`. It evaluates the formulas exactly (nothing simulated or timed). Needed by 3 lessons, none of the existing components has 2D blocks. Listed in `index.html`, `#/viz-demo` (+3 demos) and picked up by the lint.
- `thread-grid`: `values2` (second input) and `guardToggle`.
- CSS: out-of-range threads were not hatched in `thread-grid` (a later shorthand overrode the hatch; invisible in p01 where nothing is out of range); fixed for both grids. Code comments in `step-kernel` use `--code-dim` (4.47:1 failed the test).
- Glossary: memory-bound, halo, stencil, global index, out of bounds, broadcasting added; `tile` now reads "a small piece of the data, such as a square piece of a matrix" (p09's tile is 1D).
- `tests/browser_lessons.py` now finds every standard-2 lesson by itself, steps `grid-2d` (clicks, arrows, sliders, every variant, summary compared with an independent calculation in Python, broadcast values) and the guard switch.

### Verification (after the last edit, in order)

1. `python3 -m unittest discover -s tests`: 51 tests OK.
2. `python3 pz.py lint-lessons --compile`: 23 lessons, 10 at standard 2, 0 failing, exit 0.
3. `python3 tests/browser_lessons.py --port 8140 --cdp-port 9348`: 2556 checks, 32675 text elements contrast-checked, 0 failed, 535 screenshots (all 10 lessons and the demo, 1280 and 360 px, dark and light, reduced motion). A quick run earlier found the comment contrast 4.47:1 (fixed).
4. `python3 pz.py verify`: 23/23 OK, exit 0.

Unchanged files: sha256 of every file except lesson.md, meta.json and data.json in the 7 puzzle directories is identical before and after; meta.json is identical except `"standard": 2`. Arena code not changed, no arena verify.

### Open issues

- The x-as-row kernel in the p04 chart was compared with the reference on a 1000 x 777 matrix and agrees (one-off check, not in the measure script).
- The cold readers did not see the pictures; the owner's review covers them.
- The p06 and p09 explanations of the slowdown at small blocks are partial ("part of the reason"), not proven.

## Phase V2 batch 2 (p10, p11, p12, p13, p14, p15, p17)

All numbers were measured on the NVIDIA GeForce RTX 4070 Ti SUPER (driver 615.71.09, nvcc 13.4) on 2026-11-01 with `python3 learning/measure/measure_v2b.py` (new; programs in `learning/measure/v2b/`, wrong solutions in `learning/measure/v2b/mistakes/`). Timings: GPU woken first, median of 15 samples, 5 program runs, values differing by more than 15 percent flagged (none were). Every wrong solution quoted in a lesson was run through `pz.py check --file` with a scratch PZ_WORKSPACE; the full messages are stored in each `data.json` under `checks`, and `tests/test_lint.py` now fails if a quoted message is not there. The owner's server was never touched; my server (port 8141) and Chrome were stopped at the end.

### Lessons

| Lesson | Visual | Teaches | Prose words before / after | Cold reader |
|---|---|---|---|---|
| p10 Dot Product | `scan-tree` reduce (a, b, 8 slots), chart | tree in 8 rounds, 9 barriers; one block 1324 cycles against 6926 for one thread adding 256 products (5.2x); launch 1.46 vs 3.54 µs | 600 / 550 | 100/100, 1 attempt |
| p11 1D Convolution | `step-kernel` (block 0: tile, halo, filter), chart | the right halo; the shared copy gives no speed-up: 0.871 ms against 0.872 ms at 256 threads (616 of 672 GB/s), 4.7x slower at 8 threads | 518 / 559 | 100/100, 1 |
| p12 Prefix Sum | `scan-tree` scan, `race`, chart | read/barrier/write/barrier; 1793 additions against 255; with 16384 blocks the one-barrier version gave 14.6 to 24.9 percent wrong values, in place 30 to 46 percent, no trailing barrier 98.7; one block (the tests) was right in 600 of 600 runs for the first two | 652 / 546 | 100/100, 1 |
| p13 Prefix Sum Across Blocks | `scan-tree` blocks, chart | three launches: 2.25, 1.65 and 1.49 µs, 5.39 µs together | 738 / 555 | 100/100, 1 |
| p14 Row Sum | `scan-tree` reduce with a block-stride loop, chart | at 4096 x 4096 block-stride and contiguous-piece kernels both 0.106 ms (634 GB/s); at 4 x 16777216 1.51 against 6.32 ms and only 4 of 66 SMs have work | 631 / 539 | 100/100, 1 |
| p15 Naive Matrix Multiply | `step-kernel` (one thread's loop on 2D matrices), chart | 0.791 ms at 1024^3 (2714 GFLOP/s); all loads from DRAM at peak would take 12.78 ms (computed), L1 hit rate 87.65 percent, 67.1 M load instructions; x as the row is 4.3x slower | 740 / 592 | 100/100, 1 |
| p17 Warp Sum | new `warp-lanes`, chart | shuffle 28 cycles, add 6.8, shared load 24; shuffles 4.98 vs 8.92 µs on 2^20 floats (1.8x), 0.44 vs 0.52 ms on 2^26 | 709 / 588 | 100/100, 1 |

Whole-file words after: 837, 1252, 951, 889, 844, 1202, 931 (before: 970, 919, 994, 993, 880, 975, 1016).

### Findings that changed old claims

- p10: the barrier inside the `if`, no zero padding for spare threads, and a first stride of 256 each pass all 3 tests and memcheck, racecheck and synccheck. The old text said the divergent barrier may hang or be caught by synccheck; not on this GPU for this code. `return` before the barrier also passes.
- p12: a scan with one barrier per round, or in place, passes the tests and fails only with many blocks; racecheck is the only thing that sees it. A barrier inside the `if` is correct in every run and clean in every tool, but undefined in CUDA.
- p17: the old 8-lane diagram was wrong: with `v += __shfl_down_sync`, lanes at the top add their own value (they double), they do not stay unchanged; the 32 values read back from the GPU are in `data.json` and the page is compared with them. Offsets 1, 2, 4, 8, 16 also give the right sum in lane 0, so the old question "why 16 down to 1" had no correctness answer. Early return passes all tests, memcheck and synccheck (0 errors). "A shuffle is about as fast as an arithmetic instruction" was false: 28 cycles against 6.8 (loop overhead included in both).
- p14: coalescing is not visible at 4096 x 4096 (equal times); it shows with 4 long rows.
- p15: the old roofline claim ("memory-bound, capped near 170 GFLOP/s") is false for this kernel: it reaches 2714 GFLOP/s because the L1 cache serves most loads. p15 and p16 now agree (L1 hit 87.65 and 87.6 percent, 67.1 M load instructions; the 1024^3 time is 0.791 ms here and 0.828 ms in p16's earlier run, 4 percent apart, inside the run-to-run range).
- p11: the shared copy of tile and filter gives no speed-up (as in p09).
- Racecheck error counts and whether the first report says RAW or WAR change between runs; the lessons say so.

### Kit changes

- Title bug: titles of `thread-grid`, `grid-2d` and `warp-lanes` take placeholders filled in live (`{rows}`, `{cols}`, `{blockX}`, `{blockY}`, `{elements}`, `{blockSize}`, `{blocks}`, `{valid}` ...). p06, p07 and the demo now use them (only the title text in their lesson.md changed). The lint rejects a fixed number in the title of a block with `controls`; the browser test checks the title after every slider move and that no slider visual has a fixed number.
- New `scan-tree` (modes reduce, scan, blocks; block-stride gather) and `warp-lanes` (shuffle down or xor, order, lanes without data load 0 or return early, clickable lanes). Both say "Simulated". Browser test: every row of every step of scan-tree is compared with an independent Python calculation; warp-lanes is compared for 9 settings with Python and, for the default input and the three shuffle kinds, with the 32 values read back from the GPU. 5 new demos on `#/viz-demo`. Buttons, keyboard, reduced motion, 360 px, contrast and overflow are covered by the existing tests.
- Glossary: reduction, tree reduction, prefix sum, convolution, filter, stride, block-stride loop, lane, shuffle, mask, atomic operation, clock cycle. Aliases that would have broken p04 or p08 (scans, reductions, convolutions, clock cycles) were left out.
- `lint.py` compiles code blocks with `MAX_CONV` defined; `docs/TEACHING_GUIDE.md` documents the new components, title placeholders and the quoted-message rule.
- `tests/test_lint.py`: what/where/when check now covers every standard-2 lesson; new test for quoted messages.

### Cold readers

7 fresh Sonnet subagents (lesson text with numbers filled in, starter, glossary, own PZ_WORKSPACE): all 7 solved on the first attempt, 100/100. Fixes from their reports: p12 "last 2k numbers" corrected and the 1793 formula added, "store nothing" made plain; p13 and p14 skeletons now say what the scan and the tree are; p15 L1/L2 sentence, GFLOP/s unit, fill-pattern explanation; p17 mask sentence. Not fixed: the readers could not see the pictures (the owner's review covers them); the "lockstep" in the glossary entry for warp against "never assume lockstep" in p17 (glossary text not changed in this batch); the p15 skeleton is close to the answer (as in p16).

### Open issues

- `warp-lanes` divergence is not built (no lesson needed it).
- The racy runs in p12 vary a lot between runs (stated as ranges).
- The p12 variant "no barrier after the write" fails every run in this build (98.7 percent wrong) but only 0.07 percent wrong when it shared a kernel with other variants through a runtime switch; the stored number uses separately compiled kernels, as the checker does. This shows that such results depend on the generated code.


## Phase V2 batch 3 (p18, p19, p20, p21, p22, p23)

After this batch all 23 lessons are at standard 2. Numbers were measured on the NVIDIA GeForce RTX 4070 Ti SUPER (driver 615.71.09, nvcc 13.4) on 2026-11-01 with `python3 learning/measure/measure_v2c.py` (new; programs in `learning/measure/v2c/`, wrong solutions in `learning/measure/v2c/mistakes/`; it imports helpers from `measure_v2b.py`, which now only runs `main()` when executed). Same method as batch 2: GPU woken, median of 15 samples, 5 program runs, spread stored, values more than 15 percent apart flagged (none were). Nsight Compute counters and the values read back from the GPU come from one run (the 5 runs of the read-backs were identical). Nothing else of mine ran during a measurement. Every wrong solution quoted in a lesson was run through `pz.py check --file` with a scratch PZ_WORKSPACE; the results are in each `data.json` under `checks` (now also with the perf tier). The machine was rebooted before the final checks (driver is now 620.70.06, kernel 7.3.3); the stored measurements keep the old driver in their `machine` entry.

### Lessons

| Lesson | Visuals | Teaches | Prose words before / after | Cold reader |
|---|---|---|---|---|
| p18 Reduce Sum | `scan-tree` (grid-stride loop then tree), `warp-lanes`, 2 charts | four levels; one atomic per element 23.1 ms, per thread 0.400, per warp and per block 0.106 (631 of 672 GB/s); grid sweep: 33 blocks 0.164 ms, 66 blocks 0.116, 132 to 4096 blocks 0.106 to 0.107, 65537 blocks (no loop) 0.114; reference result identical in 40 runs, per-element version 39 or more different results | 825 / 556 (+91 deeper) | 100/100, 1 attempt |
| p19 Filter | new `warp-compact`, chart | ballot mask, popcount rank, base from an atomic; naive 0.288 ms, hand-written warp version 0.290, block version 0.164; Nsight: 524288 warp-wide atomics for naive AND warp version (the compiler already merges them), 65536 for the block version; output order: 32160 of 8388607 adjacent pairs go backwards (block version), none within a block or warp | 815 / 593 (+35) | 100/100, 1 |
| p20 Transpose | new `memory-access`, chart | sectors per warp access and bank passes; copy 0.232 ms, naive 0.684, tile[32][32] 0.2465, tile[32][33] 0.246; Nsight: naive store 32 sectors per request vs 4; shared load 32.2 passes unpadded vs 1.0 padded; cycles per shared load 32.0 vs 3.4 (8 warps) and 96.7 vs 34.8 (dependent chain) | 975 / 585 (+55) | 100/100, 1 |
| p21 Histogram | `race` x 2 (plain steps and atomicAdd), 2 charts | lost update; without atomics 99.3 percent of increments lost in global memory, 25.2 percent (uniform) and 89.2 (skewed) in a private shared copy; naive 15.3 ms uniform and 30.5 skewed, private 0.267 both, private with 4 bytes per thread 0.120; time against number of different values: 1 or 2 values 31 ms, 16 values 12.1 ms; Nsight: 2097152 global atomic instructions vs 4096 | 825 / 532 (+61) | 100/100, 1 |
| p22 Softmax | new `softmax-numerics`, chart | float32 overflow (exp above 88.72 is inf, outputs 0, 0, nan at s = 86), underflow (nan for s <= -110), wrong digits without any nan near s = -100 (0.08989 against 0.09003); naive 2.22 ms, reference 0.234 (574 GB/s), `__expf` 0.234, no maximum pass 0.234 | 983 / 598 (+66) | 100/100, 1 |
| p23 Tensor Core GEMM | new `fragment-layout`, chart | fragment layout read back from the GPU; float accumulator max error 3.0e-4, half accumulator 0.375, rounding inputs to half 0.020; naive 6.52 ms (2.6 TFLOP/s), wmma 0.892 (19.3), cublasGemmEx 0.2045 (84.0, identical output) | 1010 / 594 (+64) | 100/100, 1 |

Whole-file words after: 1012, 948, 916, 972, 923, 940 (before: 1007, 1139, 1427, 1102, 1279, 1386).

### Claims overturned or removed

- p18: the old "float result may vary between runs" is true only for the per-element version; the reference gave one result in 40 runs. "A few blocks per SM is enough" now has the sweep. A read past `warp_sums[8]` is not caught by any test or sanitizer. A loop that stops one element early passes 3 of 4 tests (the tolerance is 1e-5 of the sum of absolute values).
- p19: the old note that nvcc rewrites the naive atomic is confirmed by counters (same count and time as the hand-written warp version). Early return before the ballot passes all 5 tests and all sanitizers.
- p20: "a bank conflict makes a shared load about 32 times slower" holds for passes (32.2 vs 1.0) and throughput (32 vs 3.4 cycles), not for latency (96.7 vs 34.8 cycles, 2.8 times). Padding does not change the time.
- p21: "atomics live in the L2 cache" and "the compiler combines same-address atomics in a warp" removed (not measured). "Loading 4 bytes would be faster" confirmed (2.2 times). Contention is not a straight line in the number of values; the dip at 16 values was not investigated. racecheck reports nothing for a missing barrier before the merge, though the counts are wrong, and nothing for non-atomic global increments.
- p22: the old `__expf` and 1 TB/s remarks replaced by measurements. A running maximum starting at 0 and an early return for threads without a column are not what the tests catch the same way: the first fails one test, the second passes all.
- p23: removed "puzzle 16's float kernel ~3.5 TFLOP/s", "far from peak" (now measured against cuBLAS), "GTX 16 series exception", and the alignment rules (not tested here). Tensor-core accumulation was on average 4.6 times less accurate than a scalar float loop, not "exact".

### Kit changes

- New components (all in `web/viz/`, listed in `index.html`, 4 demos on `#/viz-demo`, documented in `docs/TEACHING_GUIDE.md`): `warp-compact` (ballot, rank, atomic counter; simulated), `memory-access` (address arithmetic: sectors and bank passes), `softmax-numerics` (float32 rounding after every operation; simulated; shows the GPU read-back), `fragment-layout` (measured layout). CSS added to `viz.css`.
- Browser test: every setting of `warp-compact` against an independent Python calculation; `memory-access` addresses, sectors and passes against Python and against the Nsight counters in `p20_transpose/data.json`; `softmax-numerics` at all 25 measured shifts against an independent float32 calculation and against the GPU values; `fragment-layout` owners of all three fragments against the read-back, plus the lesson sentence about lanes 4g to 4g + 3. New option `--only p18,p19,demo`. The generic step check now needs at least 2 steps (a 2-step visual cannot be walked back after the last step).
- Glossary: 17 terms added; `tensor core`, `softmax` and `overflow` are `"lint": "loose"` because earlier lessons (p14, p16) already use those words and must not be edited.
- `checker/lint.py` compile check also defines `BLOCK_ROWS`. `measure_v2b.run_check` now also stores perf rows. `learning/measure/measure_v2b.py` no longer runs on import.

### Cold readers

6 fresh Sonnet subagents (lesson with numbers filled in, starter, glossary; own PZ_WORKSPACE under V2c): all 6 completed before the interruption, all 100/100 on the first attempt, gold. Fixes from the reports: p18 skeleton now names `__shfl_down_sync(0xffffffff, ...)`, the start index and that step 4 and 5 are in warp 0; p19 skeleton says no early return before the barriers; p20 skeleton gives the output column and row and the swapped guard; p22 the three equal timings are said to be equal; p23 skeleton gives the early-return condition and all pointers and `ldm`. Not fixed: readers could not see the pictures; the p19 block recipe is only described, not shown (kept on purpose); a p20 reader noted 32 and 3.4 cycles against 96.7 and 34.8 are different measurements (the lesson says so only briefly).

### Verification (after the last edit)

1. `python3 -m unittest discover -s tests`: 52 tests OK, exit 0.
2. `python3 pz.py lint-lessons --compile`: 23 lessons, 23 at standard 2, 0 failing, exit 0.
3. `python3 tests/browser_lessons.py --port 8142 --cdp-port 9350`: 10751 checks, 93655 text elements contrast-checked, 0 failed, 1192 screenshots, exit 0. (An earlier run on the 6 lessons and the demo found only a test artifact for the 2-step `memory-access` visual, fixed in the test.)
4. `python3 pz.py verify`: 23/23 OK, exit 0 (naive tiers: p18 very slow 205.7x, p19 bronze 1.82x, p20 slow 2.92x, p21 very slow 53.6x and 106.1x, p22 very slow 10.1x, p23 very slow 7.0x).
5. `python3 pz.py arena verify`: first run on the old boot: 70 problems OK, then problem 071 timed out and 072 to 120 reported "self-test run did not finish: crash" (the machine was rebooted around then: kernel 7.2.8 to 7.3.3, driver 615.71.09 to 620.70.06; the cause was not investigated further). Second run after the reboot, nothing changed: 120 OK, 0 BAD, exit 0.

Hashes: sha256 of every file except `lesson.md`, `meta.json` and `data.json` in the 6 puzzle directories is identical before and after; `meta.json` differs only by `"standard": 2`. The project's `workspace/` was not touched (hashes before and after equal).

### Open issues

- The browser test and `pz.py verify` ran on the old boot; unittest, lint and the arena rerun were also checked after the reboot, `pz.py verify p18` passed after it. The browser test was not repeated after the reboot (no file it reads had changed).
- The racy numbers (lost increments, wrong counts of racy kernels, the first sanitizer hazard being RAW or WAR) vary between runs; the lessons quote only deterministic text or say "different in each run".
- The dip at 16 values in the p21 contention chart and the arena failure on the old boot are unexplained.
- Readers did not see the pictures; the owner's review covers them.

## Phase T1: Triton checker and puzzles T01-T03

Status: done on 2026-11-12, RTX 4070 Ti SUPER, driver 620.70.06, torch 2.15.0+cu134, triton 3.9.0. Scratch, logs and screenshots: `/tmp/claude-0/-root-Cuda-Code/12b88584-4c28-4d6e-903b-6c97cb27ac0b/scratchpad/T1`.

### What was built

- **Runner** (`checker/runner.py`): `check_triton` in `RUNNERS["triton"]`. Each run is a fresh child process through `runner._run` (own process group, killed on timeout, default 45 s, `time_limit` in meta.json overrides). `_run` gained an optional `env` argument (CUDA callers unchanged). The environment comes from the detector (`system.triton_python`, `system.triton_child_env`: CPATH, `TRITON_DEFAULT_FP_FUSION=1`, `TRITON_CACHE_DIR`). Cache: app `build/triton-cache`; tests and `pz.py verify` set their own (`PZ_TRITON_CACHE`). A damaged cache entry ("device kernel image is invalid") is deleted and the run repeated once. `parse_harness_output` only gained a `compile_error` event.
- **Harness** (`checker/harness_triton.py`): same events as harness.cuh plus `compile_error`. Events are `@@PZ:<nonce> {json}` written to a duplicate of fd 1; the runner turns lines with this run's nonce into plain `@@PZ` and prefixes any other `@@PZ` line with "(not an event)", so user prints, `tl.device_print` and forged events cannot change a result. User code is a real file (`your_code.py`). The test's `pz.warmup` forces a first launch, so `CompilationError`/ptxas errors become Compile Error and the rest Runtime Error; Triton's "line:col" is mapped to the file line with `def_file_line_number + line - 1`, nested helper calls give both lines. Guard canaries: 4 MiB of 0xA5 each side of outputs, 1 MiB of 0xFF (NaN) around inputs; inputs are checked for changes; the launch is counted (`JITFunction.run` hook) and the grid and constexpr arguments are shown as chips. Benchmark: 0.3 s GPU warm-up, then 15 samples of enough back-to-back launches for at least 5 ms, median. Perf tiers: the Triton reference (median of 3 harness runs, cached by source, device, versions) with CUDA's thresholds (`perf_tier`).
- **Static rules** (`checker/triton_rules.py`, `ast` only, imports resolved through aliases): `jit_kernel`, `forbid_calls` (dotted globs and `.method`, scope host/jit/any, `@tensor_methods`, `@escapes`), `host_tensor_math`, `masked_memory` (every tl.load/tl.store has a non-constant mask), `requires_calls`, `forbid_imports`; per puzzle in meta.json.
- **UI**: results.js shows verdict, "Memory (partial)" score segment, a "Memory check (partial)" section with Checked / Not checked lists, "Not checked in Triton: data races", rule messages, `your_code.py:N` links; renderRunning and timeout text per language. thread-grid has Triton wording (programs, lanes, `offsets`, mask). Glossary terms can carry a `"triton"` wording. `lint.py` compiles `python compile` blocks in the Triton environment. `pz.py check/verify --track triton` work.
- **Puzzles** `puzzles_triton/t01_map`, `t02_zip`, `t03_masks` (meta, lesson, starter, solution, test.py, data.json; naive.py for T02 and T03). T01: harness launches (no mask). T02: you write kernel and launch, perf scored (50/20/30). T03: any n, mask required by an AST rule, perf scored. Data: `learning/measure/measure_triton.py` (7 fresh-process rounds, median, min/max; first_launch with an empty cache; compute-sanitizer memcheck on the Python process).

### Verdicts and what they check

Compile Error (syntax error, or Triton/ptxas error at the first launch); Time Limit Exceeded; Runtime Error (any other exception, illegal address; the CUDA context is then dead and later tests are skipped); Wrong Answer; Memory Error (a damaged guard zone only; partial); Rule Violated (static rule, score halved, not solved); Accepted. **No Race Detected.** Not checked and said so in the UI and the lessons: out-of-bounds reads, small overruns inside allocator blocks, writes that skip the guard zones, data races. compute-sanitizer is left out of the checker: on the same overrun program it reported 0 errors with the default allocator (data.json `t03_masks.sanitizer`).

### Bug variants (50 files in `/tmp/claude-0/-root-Cuda-Code/12b88584-4c28-4d6e-903b-6c97cb27ac0b/scratchpad/T1/bugs/v`, run through the real runner, record=False)

| Puzzle | Variant | Verdict |
|---|---|---|
| T01 | pid left out of offsets / pid instead of pid*BLOCK / no store | Wrong Answer |
| T01 | extra store 4096 elements past the end | Memory Error |
| T01 | store 300M elements away | Runtime Error (illegal address) |
| T01 | torch class replaces the kernel (no jit, no launch) | Wrong Answer + rule failed |
| T01 | no @triton.jit | Runtime Error + rule failed |
| T01 | syntax error / tl.arange(0, 100) / undefined name | Compile Error x3 |
| T01 | hang (atomic spin) | Time Limit Exceeded |
| T01 | extra kernel parameter / exception at import | Runtime Error x2 |
| T02 | b without pid / a+a / grid half / BLOCK 8192 > n | Wrong Answer x4 |
| T02 | grid one block too many | Memory Error |
| T02 | grid x8 | Runtime Error (illegal address) |
| T02 | torch.add, no kernel | Wrong Answer + rule failed |
| T02 | torch with a dummy launch / .copy_ | Rule Violated (score 39) x2 |
| T02 | syntax / shape mismatch / missing constexpr | Compile Error x3 |
| T02 | hang | Time Limit Exceeded |
| T02 | missing argument / ValueError | Runtime Error x2 |
| T02 | unneeded mask (control, not a bug) | Accepted, 100 |
| T03 | no mask / store unmasked / constant mask / mask <= n / extra store | Memory Error x5 |
| T03 | load unmasked only | Rule Violated (50): **not detectable at run time** (a read leaves no trace); only the AST rule finds it, and the lesson says so |
| T03 | mask > n / grid n // BLOCK / no pid | Wrong Answer x3 |
| T03 | torch, no kernel | Wrong Answer + rule failed |
| T03 | torch with dummy launch | Rule Violated (39) |
| T03 | syntax / undefined name | Compile Error x2 |
| T03 | hang | Time Limit Exceeded |
| T03 | ZeroDivisionError / AttributeError | Runtime Error x2 |

Every bug is non-Accepted; the one Accepted file is the labelled control. (A first hang variant using a plain `while tl.load(...)` loop was optimised away by the compiler and returned Accepted; the final hang files spin on `tl.atomic_add` and time out after 45 s.)

### Timing stability (`pz.py verify --track triton`, 10 runs, exit 0 every time)

| | tier | ratio over 10 runs |
|---|---|---|
| T02 solution | gold | 0.96 to 1.02 |
| T02 naive (BLOCK_SIZE 1) | very slow | 27.57 to 28.66 |
| T03 solution | gold | 0.97 to 1.01 |
| T03 naive (BLOCK_SIZE 32) | silver | 1.39 to 1.45 |

Tiers were identical in all 10 runs. The naive blocks were chosen from a measured grid so that the ratio sits in the middle of a tier (BLOCK 8 gave 4.9x and BLOCK 16 gave 2.57x: too close to the 5.0 and 2.5 limits). Caveat: the reference is cached after one measurement (median of 3), so these 10 runs vary the user side only. A cold-reader agent that ran at the same time as two others got bronze (1.04 ms against 0.555 ms) with BLOCK_SIZE 1024, the reference's own choice, so timings are not reliable under concurrent GPU use.

### Lessons

| | prose / deeper words | visuals | cold reader |
|---|---|---|---|
| T01 Map | 545 / 46 | thread-grid (Triton labels, block-size slider) | solved at attempt 1 (100) |
| T02 Zip | 518 / 38 | step-kernel, 2 chart-measured (block size, extra arithmetic) | solved at attempt 1 (100, gold) |
| T03 Masks | 556 / 43 | thread-grid with a mask toggle, chart-measured (mask cost) | solved at attempt 1 (85; bronze because 3 agents shared the GPU) |

Each has a collapsed "The same thing in CUDA" panel with a compiled CUDA block and a link. Fixed after the readers: explicit offsets formula and example, "1024 is a good BLOCK_SIZE", the launch in T03, a load example, a comma-tuple example, why reads and races are not checked, the num_warps aside. Not fixed: "guard" (glossary) and "guard zone" sound alike. Readers did not see the pictures.

Measured numbers (GPU, date, method in each data.json): first launch 605 ms against 0.008 ms later; BLOCK_SIZE 1 against 1024 over 33.5M floats 22.5 against 0.81 ms; 256 extra multiply-adds do not slow the add, 1024 do; mask 0.559 ms against 0.539 ms without; an unmasked kernel overran by 24 lanes (n = 1000) and 1019 lanes (n = 5); memcheck 0 errors (default allocator), 101 with the caching allocator off.

### Verification (after the last edit)

- `python3 -m unittest discover -s tests`: 71 tests OK (new `tests/test_triton.py`, 19 tests: AST rules, event scrubbing, harness events, forged events, device_print noise, compile-error line mapping with a nested helper under a multi-line def, syntax error line, runtime against compile error, guard damage, hung kernel; two E1 tests that assumed an empty Triton track were updated).
- `pz.py lint-lessons --compile` (CUDA 23 lessons, exit 0) and `--track triton --compile` (3 lessons, exit 0).
- `tests/browser_lessons.py` (all lessons of both tracks, 1280 and 360 px, both themes, reduced motion, plus a real Triton Run on each puzzle at both widths, a Memory Error run and a Compile Error run): 11261 checks, 0 failed, exit 0.
- `pz.py verify --track triton` x10: exit 0 every time. `pz.py verify`: 23/23 OK, exit 0. `pz.py arena verify`: 120/120 OK, exit 0.

### Deviations and open issues

- `_run` got an `env` parameter and `parse_harness_output` a `compile_error` branch (both additive).
- The "Sanitizer" score segment is "Memory (partial)" for Triton; CUDA is unchanged.
- T01 has no perf (the harness chooses the launch); T02 and T03 score perf, which CUDA puzzles 1 to 3 do not.
- Every run compiles at the first launch: a Run takes about 1.4 s warm and 2 to 10 s with perf.
- Timing is unreliable if something else uses the GPU at the same time.
- Not tested: heavy desktop GPU use, a hang while another GPU job runs, macOS.

### Orchestrator review of Phase T1 (2026-11-12)
Re-run independently: unittest 71 OK; lint CUDA 23/23 and Triton 3/3 at standard 2, 0 failing; `pz.py verify --track triton` 3/3 (T02 naive very slow 25.96x, T03 naive silver 1.28x); `pz.py verify` CUDA 23/23. Three bugs of my own on T03 were caught: store mask `offsets < n + 1` gave Memory Error (caught only at the large size, where the overrun reaches the guard zone; the small sizes stay inside allocator blocks, as the lesson says), a host-side `out[:] = a + 10` gave Rule Violated (39), and one wrong element gave Wrong Answer. Screenshots of the T01 thread-grid, T02 step-kernel and the T03 Memory Error panel look right. workspace/ and the owner's server were untouched. T1 accepted. T2 batch 1 (T04-T06) handed to DeepSeek Flash via opencode.

### Phase T2 batch 1 (T04-T06, 2026-11-12)

Built three Triton puzzles in `puzzles_triton/`: `t04_map2d` (2D grid, two program ids, `[:, None]` / `[None, :]`, row stride, 2D mask), `t05_broadcast` (column vector + row vector into a matrix block) and `t06_block_size` (the learner picks `BLOCK_SIZE` from a measured curve). Each has meta.json at standard 2, a starter that compiles and gets Wrong Answer, a reference solution, a naive solution, tests at sizes that are not multiples of the block with one heavy timed test, a measured lesson, and a collapsed CUDA panel. T04/T05/T06 are perf scored; their naive tiles/blocks sit in the middle of the silver tier.

Measurements were made with `python3 learning/measure/measure_triton.py --rounds 5 --puzzles t04_map2d,t05_broadcast,t06_block_size`; `bench.py` gained `map2d`, `broadcast` and `scale_shift`, and the script gained `--puzzles` and `--checks-only`. The T01-T03 `data.json` files were not rewritten. Key numbers (RTX 4070 Ti SUPER, 2026-11-12): 2D map over 4097 x 8191, 16 x 2 block 0.706 ms against 16 x 8 block 0.471 ms; broadcast 32 x 8 block 0.241 ms against a full-matrix 2D map 0.474 ms; scale-and-shift over 33554437 floats, `BLOCK_SIZE` 8 2.33 ms, 128 0.47 ms, 32768 1.91 ms (510 spills), 65536 2.01 ms (1030 spills), with 4 warps / 128 threads at every size.

`python3 pz.py verify --track triton`, three runs, exit 0 every time:

| puzzle | solution | naive tier | naive ratios (3 runs) |
|---|---|---|---|
| T04 | 100, gold | silver | 1.41, 1.40, 1.40 |
| T05 | 100, gold | silver | 1.39, 1.39, 1.39 |
| T06 | 100, gold | silver | 1.43, 1.43, 1.42 |

Tiers were identical in all three runs. Eight deliberate bug variants per puzzle were checked from the scratchpad; all 24 were non-Accepted: T04 Wrong Answer x4, Memory Error x2, Rule Violated x1, Runtime Error x1 (transposed stride reaches far outside the buffer); T05 Wrong Answer x5, Memory Error x1, Rule Violated x1, Compile Error x1; T06 Memory Error x3, Wrong Answer x2, Compile Error x2, Rule Violated x1.

Checks after the last edit: `pz.py lint-lessons --track triton --compile` 6 lessons, 0 failing, exit 0; `pz.py lint-lessons --compile` (CUDA) 23 lessons, 0 failing, exit 0; `python3 -m unittest discover -s tests` 71 tests OK, exit 0; `tests/browser_lessons.py --only t04,t05,t06 --skip-runs` 682 checks, 0 failed, exit 0.

Deviations and open issues: the T05 kernel follows the task's naming (`a` is the column vector, `b` the row vector), while the `grid-2d` broadcast picture and CUDA Puzzle 05 call the row vector `a`; the lesson states the mapping in one sentence. The lessons quote only messages recorded in `data.json`. A first browser run failed on T05 because the test leaves the block sliders at 2 x 2 before clicking thread 9; the visual's matrix was made 8 columns wide so that cell stays valid. The T06 large-block slowdown is attributed to register spills, which the compiler metadata measured (`n_spills` 510 at 32768 and 1030 at 65536); no SASS inspection was done.

### Phase T2 batch 1 review fixes (2026-11-12)

Review fixes for T04-T06. T05 now uses the picture's names: `out[i, j] = a[j] + b[i]`, with `a` the row vector of `n_cols` values and `b` the column vector of `n_rows` values; starter, solution, naive, tests, hints, the three mistake files, the bench and the lesson were updated, and the "opposite names" paragraph is gone. T04's reference is now a 64 x 4 block (16 x 4 measured 0.504 ms against 64 x 4 0.473 ms); the lesson states both through data placeholders. The first naive check at 16 x 2 gave ratios 1.47, 1.47 and 1.53, and 1.53 was only 0.07 below the 1.6 silver limit, so the naive solution moved to the measured 8 x 2 tile (16 elements, 1.298 ms): final ratios 2.69, 2.71 and 2.71, tier slow, at least 0.19 above the 2.5 limit. T06's naive comment now says about 1.4x, from 0.678 ms at `BLOCK_SIZE` 32 against 0.476 ms at 1024.

Measurements were remade with `python3 learning/measure/measure_triton.py --rounds 5 --puzzles t04_map2d,t05_broadcast,t06_block_size`; only those three `data.json` files changed. T05's measured 32 x 8 broadcast is 0.242 ms against 0.472 ms for the full-matrix 2D map.

Checks after the last content edit: `pz.py verify --track triton` three times, exit 0 each, identical tiers (T02 very slow, T03/T05/T06 silver, T04 slow); `pz.py lint-lessons --track triton --compile` 6 lessons, 0 failing, exit 0; `pz.py lint-lessons --compile` (CUDA) 23 lessons, 0 failing, exit 0; `python3 -m unittest discover -s tests` 71 tests OK, exit 0; browser test for t04-t06, 682 checks, 0 failed, exit 0. The 8 T05 bug variants are all non-Accepted: Memory Error (mask_less_equal), Wrong Answer (mask_only_rows, missing_col_axis, missing_row_axis, oob_store, swapped_vectors), Rule Violated (torch_cheat), Compile Error (transposed_shapes).

Deviation: `tests/browser_lessons.py` had a stale grid-2d assertion that expected "threads launched" after `web/viz/grid_2d.js` began labelling Triton units "lanes"; two regexes now accept either unit word. Without that harness fix the required browser check crashes before reporting, so it is recorded here rather than hidden.


### Orchestrator review of T2 batch 1 (2026-11-12)
Built by DeepSeek Flash (opencode) in two passes. Review found: T05 used the opposite vector names from its picture and CUDA p05 (my brief's fault; redefined as `out[i, j] = a[j] + b[i]`), T04's reference block 16x4 was 7% off the flat part of its own curve (now 64x4; naive 8x2, tier slow), and a T06 comment said "four times faster" where the data says 1.4x. I changed `web/viz/grid_2d.js` myself so Triton lessons say lane, program and mask instead of thread and guard (CUDA wording unchanged); DeepSeek widened two browser-test regexes to match. Independent re-run: Triton verify 6/6 (T04 naive 2.94x slow, T05 1.39x, T06 1.43x silver), unittest OK, lint 6 + 23 at 0 failing, full browser test 11988 checks 0 failed (both tracks). Files changed were checked by hash against the allowed list; workspace/ untouched. Batch 1 accepted.

### Phase T2 batch 2 (T07-T09, 2026-11-12)

Built three Triton puzzles in `puzzles_triton/`: `t07_reduce` (one program per row, `tl.sum`, `other=0.0`), `t08_pooling` (backward three-term sliding window from three shifted masked loads) and `t09_prefix_sum` (`tl.cumsum` per block, scan of the block totals, add the offsets; all three passes are Triton kernels). Each has meta.json at standard 2, a starter that compiles and gets Wrong Answer, a reference solution at gold, a naive solution, tests at sizes that are not multiples of the block with one heavy timed test, a measured lesson, and a collapsed CUDA panel. T07 matches CUDA Puzzle 14, T08 CUDA Puzzle 09 (same backward window `out[i] = a[i-2] + a[i-1] + a[i]`, negative index = 0) and T09 CUDA Puzzles 12 and 13.

Measurements were made with `python3 learning/measure/measure_triton.py --rounds 5 --puzzles t07_reduce,t08_pooling,t09_prefix_sum`; `bench.py` gained `rowsum`, `pooling`, `prefix` and `prefix_passes`, and the T01-T06 `data.json` files were not rewritten. Key numbers (RTX 4070 Ti SUPER, 2026-11-12): row sums over 4097 x 4093, one full-row block 0.1145 ms against an 8-lane block-stride loop 0.2332 ms; sliding-window sums over 33554437 floats, `BLOCK_SIZE` 1024 0.4744 ms, 32 0.6967 ms, 8 2.4009 ms, 16384 0.6242 ms, 65536 4.1155 ms; prefix sum over 1048573 floats, `BLOCK_SIZE` 1024 0.0243 ms, 2048 0.0240 ms, 4096 0.0238 ms, four-launch version 0.0316 ms; the three launches timed apart took 7.4, 6.9 and 8.9 us, and 20.2 us together.

`python3 pz.py verify --track triton`, three runs, exit 0 every time:

| puzzle | solution | naive tier | naive ratios (3 runs) |
|---|---|---|---|
| T07 | 100, gold | bronze | 2.03, 2.04, 2.02 |
| T08 | 100, gold | silver | 1.46, 1.46, 1.46 |
| T09 | 100, gold | silver | 1.32, 1.30, 1.32 |

Tiers were identical in all three runs. The naive settings sit mid-tier: T07's 8-lane loop is not near the 1.6 or 2.5 limit, and T08's `BLOCK_SIZE` 32 and T09's fourth launch are mid-silver. A 22-file bug set was run from the scratchpad (`bugs/t07_reduce`, `bugs/t08_pooling`, `bugs/t09_prefix_sum`); every file was non-Accepted: T07 Wrong Answer x6, Memory Error x1, Rule Violated x1; T08 Wrong Answer x6, Memory Error x1; T09 Wrong Answer x6, Memory Error x1.

Checks after the last edit: `pz.py lint-lessons --track triton --compile` 9 lessons, 0 failing, exit 0; `pz.py lint-lessons --compile` (CUDA) 23 lessons, 0 failing, exit 0; `python3 -m unittest discover -s tests` 71 tests OK, exit 0; `tests/browser_lessons.py --port 8144 --cdp-port 9352 --only t07,t08,t09 --skip-runs` 522 checks, 0 failed, exit 0.

Deviations and open issues: the required `scan-tree` visual is not Triton-aware. Its reduce frames say "slot t of shared memory", "thread t", "Thread 0 writes it to out[0]" and the Triton replacement for `{barrier}`; its blocks frames say "One block handles each chunk", "Kernel 1 (N blocks)", "Kernel 2 (one block)" and "Kernel 3 (add_offsets)". `web/viz/` was not edited, as instructed; T07 and T09 use the component because the brief requires it, and the T09 lesson names a chunk a block in one sentence. The T09 `forbid_calls` rule lists the torch compute operations (`torch.cumsum`, `torch.sum`, ...) instead of `torch.*`, because the launch function must call `torch.empty` for the two scratch arrays; the rule text says so. The T09 unmasked-offset mistake passes the small tests because the out-of-bounds read happened to return 0 there, and fails the large ones; the lesson quotes the rule message, not a NaN value. The T07 `grid_n_cols` mistake passes the three smaller tests because its store mask blocks the extra programs, and fails the 4097 x 4093 test with 4 unwritten rows. The T09 lesson is exactly 600 prose words.

Final re-run after the last lesson edit (T09 trimmed to 589 prose words; no code, test or data changed): `pz.py verify --track triton` x3 exit 0, T07 gold 1.00 / naive bronze 2.04, 2.12, 2.02; T08 gold 1.00, 1.03, 1.00 / naive silver 1.46, 1.46, 1.46; T09 gold 1.02, 1.01, 1.01 / naive silver 1.31, 1.31, 1.32. Lint Triton 9/9 at 0 failing, CUDA 23/23 at 0 failing, unittest 71 OK, browser test 522 checks 0 failed.
Last three verify runs after the T09 prose trim: T07 solution 1.00, 1.00, 1.00 / naive 2.04, 2.03, 2.03; T08 solution 1.00, 0.99, 0.99 / naive 1.46, 1.46, 1.46; T09 solution 1.02, 1.01, 1.00 / naive 1.33, 1.31, 1.33. Exit 0 each, same tiers.

### Phase T2 batch 2 review fixes (2026-11-12)

Rewrote "The code you need" in T04-T09 as skeletons with numbered comments, so the section teaches the new syntax without printing the solution. The fraction of `solution.py` non-blank, non-import lines that appear verbatim in the section is: T04 3/12 = 0.25, T05 6/15 = 0.40, T06 3/11 = 0.27, T07 3/11 = 0.27, T08 5/12 = 0.42, T09 5/25 = 0.20 (counting comments: T04 4/16, T05 7/20, T06 4/15, T07 4/16, T08 6/17, T09 6/31; all below half).

Tests now use `pz.expect_equal` with small integer-valued inputs for T04, T05, T07, T08 and T09. T06 keeps `expect_close` with `atol=rtol=1e-6` because `x * 2.5 - 1.0` may fuse into an FMA; a probe that scales the answer by 1.0001 is Wrong Answer (`out[0] expected 2.12739 but got 2.1276`). Added the edge sizes from the review: T04/T05 1 x 1000, 1000 x 1 and 1024 x 1024; T06 n = 1 and 1024; T07 1 x 6, 6 x 1 and 2 x 5000; T08 n = 1, 2, 3, 1024 and 2048; T09 n = 1, 2, 3, 1024 and 1048576. T09 uses values 0..3, so the largest prefix sum is 3,145,728, below 2^24. Every heavy timed test is kept and each puzzle's test points still sum to 100.

Added the `load_other` rule to T07, T08 and T09. T09 keeps `forbid_calls` `["torch.*", "@tensor_methods", "@escapes"]` with the four `torch.empty*`/`torch.zeros*` exceptions. T09's `add_offsets_kernel` now names its scanned-totals parameter `scanned_ptr` in solution, starter, naive and lesson. The naive `copy_totals_kernel` takes `n` and reads `tl.minimum((idx + 1) * BLOCK_SIZE, n) - 1`, so a partial last block no longer reads past `out`.

Remeasured with `python3 learning/measure/measure_triton.py --checks-only --puzzles t04_map2d,t05_broadcast,t06_block_size,t07_reduce,t08_pooling` and, because its kernels changed, `--rounds 5 --puzzles t09_prefix_sum`. Every quoted checker message was replaced with a substring of the new `data.json`; `tests/test_lint.py` passes.

Bug variants: 67 files run (46 in `bugs/t04..t09`, 21 in the reviewer's `b2/wsB`). 64 are non-Accepted: Wrong Answer 38, Memory Error 9, Rule Violated 10, Compile Error 3, Runtime Error 4. The only Accepted files are the three fake-mask files the review allows: `t07_c_fake_mask.py`, `t08_c_where_start.py` and `t09_c_fake_mask.py`.

Checks: `pz.py verify --track triton` three times, exit 0 each and identical tiers (T02 very slow, T03 silver, T04 slow, T05/T06 silver, T07 bronze, T08/T09 silver); `pz.py lint-lessons --track triton --compile` 9 lessons, 0 failing, 0 warnings for t07-t09; `pz.py lint-lessons --compile` (CUDA) 23 lessons, 0 failing; `python3 -m unittest discover -s tests` 74 tests OK; browser test for t04-t09 1201 checks, 0 failed.


### Phase T2 batch 2 cold-reader fixes (2026-11-12)

Revised T04-T09 from six cold-reader reports. T04 now says `tl.program_id` returns a block index, names the visual's code menu, shows the launch line with tensors passed straight in and constexprs as keywords, says `tl.arange` lengths must be powers of two, and explains `[:, None]` as a length-1 axis. T05 uses 4 x 4 blocks in the picture, states which vector has which shape, separates per-program loads from global re-reads, and renames the sketch vectors to `a_vals`/`b_vals`. T06 states the 4-warp default, distinguishes the Triton block from a CUDA thread block, explains spills and the 16384/32768 curve, adds the three missing chart series (all fourteen now), and shows the grid and launch lines. T07 says the store mask is the scalar `row < n_rows`, says a mask stops the memory access but every lane still receives a value, explains 2^24 and the leftover-memory value 3.39615e+38, and attributes +2 to the two empty lanes. T08 names the operation sum pooling, gives the host contract and launch line, and explains the guard-byte NaN and the two roles of `other=0.0`. T09 introduces `sums` as the `n_blocks` scratch array, gives the pass-2 argument mapping in a commented skeleton line, and says scalar loads and stores with a scalar mask are allowed. All six use the guard sentence "writes that land beyond a guard zone, skipping over it" and explain the allocator chunk in a few words.

Prose (lint): T04 597, T05 578, T06 593, T07 587, T08 598, T09 594 words. Verbatim code lines from `solution.py` in "The code you need": T04 3/12 = 0.25, T05 3/15 = 0.20, T06 3/11 = 0.27, T07 3/11 = 0.27, T08 3/12 = 0.25, T09 5/25 = 0.20 (with comments: 0.19, 0.15, 0.20, 0.19, 0.18, 0.16).

Checks after the last edit: `pz.py lint-lessons --track triton --compile` over t01-t09: 9 lessons, 0 failing, 0 warnings for t04-t09; `pz.py lint-lessons --compile` (CUDA): 23 lessons, 0 failing; `python3 -m unittest discover -s tests`: 74 tests OK; browser test for t04-t09: 1201 checks, 0 failed. The unfiltered Triton lint ran once the other agent's t10-t12 lessons existed: 12 lessons, 0 failing (warnings remain in t01-t03 and t10-t12).


### Phase T2 batch 3 (T10-T12, 2026-11-12)

Built three Triton puzzles: `t10_tile_dot` (one program computes a whole small C = A @ B with `tl.dot` and `input_precision="ieee"`; M, N and K come from 16, 32 and 64), `t11_matmul` (a 2D grid, one BLOCK_M x BLOCK_N tile of C per program, a K loop with masked `tl.dot` steps, and six strides passed as arguments) and `t12_knobs` (the same matmul with a six-entry `triton.Config` list under `triton.autotune`, key M, N and K). Each has meta.json at standard 2 with the `jit_kernel`, `requires_calls`, `masked_memory`, `load_other`, `forbid_calls`, `host_tensor_math` and `forbid_imports` rules, a starter that compiles and gets Wrong Answer, a reference solution at gold, tests with one heavy timed case, a measured lesson with a collapsed CUDA panel, a 5-round `data.json`, and three mistake files under `learning/measure/triton/mistakes/`. T11 and T12 have a `naive.py`. T10 does not score perf: at 64 x 64 x 64 the three measured forms took 0.0072-0.0075 ms, because one launch costs more than the tile; the lesson says so and no naive is needed. T10's four test shapes are 16x16x16, 32x16x64, 64x32x16 and 64x64x64; every block side is the exact power-of-two size, so there is no ragged block to test.

Measured with `python3 learning/measure/measure_triton.py --rounds 5 --puzzles t10_tile_dot,t11_matmul,t12_knobs`. `bench.py` gained `tile_dot`, `matmul`, `knobs` and `autotune_first`; `measure_triton.py` gained the three data builders and a precision argument for the error series. The T01-T09 `data.json` files were not rewritten. Key numbers (RTX 4070 Ti SUPER, 2026-11-12):

- T10: largest absolute error at 64 x 64 x 64 was 0.0074997 for `tl.dot`'s default (TF32) and 0.000002861 for `input_precision="ieee"`; at 16 x 16 x 16 it was 0.0032384 and 0.000000238. Tolerance atol 1.2e-5, rtol 0, is 4.2 times the measured reference error.
- T11: over the eight test shapes the reference's largest error was 0.00008011. A TF32 answer reached 0.0388718, the correct answer times 1.0001 reached 0.0052757, and an answer missing the last K step reached 8.6848. Tolerance atol 3.3e-4 is 4.1 times the reference error. At 1024 cubed, `torch.matmul` with TF32 off took 0.1138 ms, the Triton reference (128 x 128 x 32) 0.0874 ms, and the 16 x 64 x 16 tile 0.1700 ms.
- T12: the winner changed with the shape. At 256 cubed, 64 x 64 x 16 won at 0.010761 ms and the 128 x 128 x 32 tile took 0.020630 ms, 1.9 times slower. At 1024 cubed, 128 x 128 x 32 won at 0.087974 ms (range 0.087424-0.088043) against 0.155640 ms for 32 x 32 x 16. At 2048 cubed, 128 x 128 x 32 won at 0.685952 ms against 1.225318 ms. The first call, which compiles and tries all six configs, took 3.73 s at 8 x 8 x 8 and 2.52 s at 1024 cubed; the next 1024 call took 0.1264 ms. meta.json `time_limit` is 60 s, above 3 times the 3.73 s first call; the measured cold `pz.py check` (four harness runs) took 26.7 s, so 60 s covers it.

`python3 pz.py verify --track triton`, three runs, exit 0 each:

| puzzle | solution | naive tier | naive ratios (3 runs) |
|---|---|---|---|
| T10 | 100 (tests 70, memory 30; no perf) | - | - |
| T11 | 100, gold | bronze | 1.94, 2.00, 1.94 |
| T12 | 100, gold | bronze | 1.81, 1.85, 1.83 |

Tiers were identical in all three runs. The solution ratios were T11 1.00, 1.02, 0.97 and T12 1.01, 1.00, 1.03.

Accuracy proof from checker runs: the reference passes every test; a TF32 answer is Wrong Answer (T10 maximum error 0.00323844, T11 0.0388718, T12 0.000442803 on the 1 x 1 x 1 test); the correct answer times 1.0001 is Wrong Answer (T10 0.000385761, T11 0.000950813, T12 0.000879288); and an answer missing the last K step is Wrong Answer (T10 0.929723, T11 and T12 0.742643 on the 1 x 1 x 1 test).

41 scratchpad variants (14 T10, 13 T11, 14 T12) were run through `pz.py check`; none was Accepted. T10: Wrong Answer 5 (`tf32`, `scaled`, `missing_last_k`, `wrong_a_stride`, `oob_store`), Rule Violated 4, Compile Error 4, Runtime Error 1. T11: Wrong Answer 11, Compile Error 2. T12: Wrong Answer 10, Runtime Error 3, Compile Error 1. The nine mistake files are all non-Accepted as well (seven Wrong Answer, two Rule Violated) and their verdicts are recorded in each `data.json` under `checks`.

"The code you need" prints a skeleton on a different example, not the answer: the fraction of `solution.py` code lines (non-blank, non-comment) that appear verbatim is T10 1/22 = 0.05, T11 1/29 = 0.03 and T12 3/35 = 0.09.

Checks after the last edit: `pz.py lint-lessons --track triton --compile` 12 lessons, 0 failing, exit 0; `pz.py lint-lessons --compile` (CUDA) 23 lessons, 0 failing, exit 0; `python3 -m unittest discover -s tests` 74 tests OK, exit 0; `tests/browser_lessons.py --port 8144 --cdp-port 9352 --only t10,t11,t12 --skip-runs` 530 checks, 0 failed, exit 0.

Deviations and notes: T10 scores no perf points because the measured launches tie, so the lesson shows the equal times with `chart-measured` and teaches the error; it also uses a `step-kernel` on a 2 x 2 tile, which is the only animated visual and the one the browser test focuses before its glossary check. T11 uses `tile-walk`; its visible text still says "reused from shared memory" and "one core runs the blocks in order", which are CUDA-flavoured but describe the simulated cache model; `web/viz/` was not edited. T12's `requires_calls` rule does see decorator calls: the reference solution passes it with `triton.autotune` and `triton.Config`, which appear only in the decorator. T12's test list gained 300 x 500 x 65 after a swapped-program-id bug passed every square-grid test; T11 gained the same shape for the same reason.


### Phase T2 batch 4 (T13-T16, 2026-11-12)

Built the last four Triton puzzles. `t13_histogram` counts 256 uint32 bins with one `tl.atomic_add` per byte and forbids `tl.histogram`; `t14_softmax` is one program per row, with `other=-inf` for the mask; `t15_layernorm` walks each row in chunks in three passes, uses `tl.where(mask, x - mean, 0.0)` in the variance pass, and divides by `n_cols`; `t16_attention` is single-head scaled dot-product attention with the online softmax (`m`, `l`, `acc`, `alpha`), `BLOCK_M` 16, `BLOCK_N` 64 and `tl.dot(..., input_precision="ieee")`. Each has a standard-2 meta with the required rules, a starter that compiles and is Wrong Answer, a 5-round `data.json` measured with `measure_triton.py --rounds 5 --puzzles ...`, a lesson with a measured visual and a collapsed CUDA panel, three mistake files under `learning/measure/triton/mistakes/`, and a `naive.py` (T13 a block of 16, T14 a 32-lane loop, T15 a 32-lane loop, T16 the full score matrix in global memory).

Measured on the RTX 4070 Ti SUPER, 2026-11-12:

- T13: 15.05 ms on uniform bytes and 30.14 ms on the skewed input (nine of ten bytes are 77), 2.0 times as long; a block of 16 took 19.81 ms against 15.05 ms for a block of 1024.
- T14: the reference's largest error over the seven test shapes was 2.98e-8; the no-maximum version produced 1739 non-finite values. One block per row took 0.1079 ms and the 32-lane loop 0.1558 ms (1.44 times). Tolerance 1.2e-7, 4.0 times the measured error.
- T15: the reference's largest error over the eight test shapes was 4.768e-7; dividing by `BLOCK_SIZE` reached 690.6, an unmasked variance 1.01, and the unbiased variance 0.139. The reference took 0.1119 ms and the 32-lane loop 0.1550 ms (1.39 times). Tolerance 1.9e-6, 4.0 times the measured error.
- T16: the reference's largest error over the six test shapes was 1.788e-7; TF32 reached 4.57e-4, a skipped last key block 0.1467, and the 1.0001-scaled answer 9.5e-5; the no-maximum version produced 1024 non-finite values, and a grid of `n // BLOCK_M` programs left 12 query rows unwritten. The online version took 0.0485 ms and the full-matrix version 0.0863 ms (1.78 times). Tolerance 7.2e-7, 4.0 times the measured error.

`pz.py verify --track triton`, three runs, exit 0 each, same tiers each time:

| puzzle | solution | naive tier | naive ratios (3 runs) |
|---|---|---|---|
| T13 | 100, gold | silver | 1.32, 1.31, 1.31 |
| T14 | 100, gold | silver | 1.42, 1.42, 1.41 |
| T15 | 100, gold | silver | 1.36, 1.35, 1.34 |
| T16 | 100, gold | bronze | 1.79, 1.78, 1.79 |

Solution ratios were T13 1.00, 0.99, 1.00; T14 1.00, 1.00, 0.99; T15 1.00, 1.01, 1.00; T16 1.00, 1.00, 1.00. The T01-T12 tiers were unchanged in all three runs.

Forty scratchpad bug variants (ten per puzzle) were run through `pz.py check`; all are non-Accepted: 36 Wrong Answer, 1 Rule Violated (`t13 no_mask`), 2 Compile Error (`t13 builtin_histogram`, `t16 wrong_k_layout`) and 1 Memory Error (`t16 no_store_mask`). The twelve mistake files are also non-Accepted: Wrong Answer 9 and Rule Violated 3. "The code you need" prints a skeleton, not the answer: the fraction of `solution.py` code lines (non-blank, non-comment, imports included) that appear verbatim is T13 3/12 = 0.25, T14 3/16 = 0.19, T15 3/35 = 0.09 and T16 6/43 = 0.14 (with comments: 0.17, 0.13, 0.07, 0.12).

Checks after the last edit: `pz.py lint-lessons --track triton --compile` 16 lessons, 0 failing, exit 0; `pz.py lint-lessons --compile` (CUDA) 23 lessons, 0 failing, exit 0; `python3 -m unittest discover -s tests` 77 tests OK, exit 0; `tests/browser_lessons.py --port 8144 --cdp-port 9352 --shots ... --only t13,t14,t15,t16 --skip-runs` 1273 checks, 0 failed, exit 0.

Deviations and notes: T13's reference keeps one global atomic per byte, so the skewed input is the slow one; the private per-block histogram exists only in the CUDA panel and `tl.histogram` is forbidden. The `online` measurement in T16 is computed by `bench.py` in float32 and marked `computed`, not measured on the GPU; the step-kernel uses those values. The reused `race` and `thread-grid` components show CUDA-only words under Triton: race's hint "Press a thread's button to run its next step. Step runs a random thread; Play keeps going.", its status "Choose which thread runs next. The result depends on your order." and "All threads finished."; thread-grid's hint "Click a thread, or Tab to the threads and use the arrow keys." and its status "<N> threads launched in <B> program(s) of <BS>". `web/viz/` was not edited.

Correction to the batch-4 entry: the twelve mistake files are 10 Wrong Answer and 2 Rule Violated (T13 torch_cheat and T14 torch_cheat), not 9 and 3.


### Phase T2 batch 3 review fixes (T10-T12, 2026-11-12)

Fixed review findings 3 and 5-14 in `puzzles_triton/t10_tile_dot`, `t11_matmul` and `t12_knobs`. Findings 1, 2 and 4 were already closed in `checker/triton_rules.py` (`dot_ieee`, `autotuned_kernel`, alias resolution); the lessons now state the rules the checker enforces: every `tl.dot` passes `input_precision="ieee"`, and T12 needs at least four `triton.Config` entries with `key=["M", "N", "K"]`.

Tests and data. T10 gained 20 x 24 x 17, 1 x 32 x 16 and 32 x 1 x 16, so the block sides (32, 1, 32) are larger than the matrix sides and `other=0.0` is observable; an always-true-mask variant is now Wrong Answer instead of Accepted. T11 and T12 gained a transposed-view input test (48 x 40 x 24, strides (1, 48) and (1, 24)) and a column-slice output test (40 x 30 x 24, row stride 37); kernels that ignore the six strides are now Wrong Answer. Test totals are T10 7 cases (points 20, 20, 25, 15, 10, 10, 35), T11 10 cases and T12 8 cases. Re-measured with `python3 learning/measure/measure_triton.py --rounds 5 --puzzles t10_tile_dot,t11_matmul,t12_knobs`, then `--checks-only --puzzles t11_matmul` after raising the stored checker output to 8000 characters so the memory summary line is in `data.json`:

- T10: at 64 x 64 x 64 the TF32 error is 0.0074997 and the `ieee` error 2.861e-6; at 16 x 16 x 16 they are 0.0032384 and 2.384e-7. The three timing medians at 64 x 64 x 64 were all 0.0073 ms, with the rounds spread from 0.0072 to 0.0079 ms. This supersedes the batch-3 entry's 0.0072-0.0075 range and its "one launch costs more than the tile" explanation; that unmeasured claim is gone.
- T11: over the ten test shapes the reference's largest error is 8.01086e-5, a TF32 answer 0.0388718, the 1.0001-scaled answer 0.0052757 and the answer missing the last K step 8.6848. At 1024 cubed, `torch.matmul` with TF32 off took 0.1172 ms, the Triton reference 0.0885 ms and the 16 x 64 x 16 tile 0.1738 ms. The store-without-mask mistake now reports 9 damaged guard zones and the lesson quotes that summary line.
- T12: at 256 cubed the 64 x 64 x 32 config won at 0.010736 ms and the 128 x 128 x 32 tile took 0.020630 ms (1.9 times); at 1024 cubed 128 x 128 x 32 won at 0.089028 ms against 0.155640 ms for 32 x 32 x 16; at 2048 cubed it won at 0.687572 ms against 1.225318 ms. The first call took 3.75 s at 8 x 8 x 8 and 2.53 s at 1024 cubed; the next 1024 call took 0.1305 ms. The six configs are listed as c0-c5 in a table, `num_warps` and `num_stages` are defined, and the charts state 5 rounds, min-max bars and medians.

Lesson corrections: T10's skeleton is A@B with `b_ptr` (not A@A), the tensor-core wording now says the default TF32 path uses tensor cores while `"ieee"` uses float32 multiply-adds on the CUDA cores, and every "at least 16" claim became "M and N at least 1, K at least 8". T11's "The code you need" uses the starter's real signature, defines `kk = k * BLOCK_K + rk`, uses `kk[None, :]` for A's mask and `kk[:, None]` for B's, stores with both strides, and keeps the `program_id(0)` = row tiles convention in prose, hint and skeleton. T12 shows the six configs, fixes `best = min(times, key=times.get)`, defines `META`, moves the 2-D grid requirement into the task, and quotes `out.copy_(torch.matmul(a, b))`. All three lessons compile and have no lint warnings: T10 598 prose words, T11 594, T12 595.

`pz.py verify --track triton t10_tile_dot t11_matmul t12_knobs`, three runs, exit 0 each, identical tiers:

| puzzle | solution | naive tier | naive ratios (3 runs) |
|---|---|---|---|
| T10 | 100 (tests 70, memory 30; no perf) | - | - |
| T11 | 100, gold | bronze | 1.92, 1.93, 1.92 |
| T12 | 100, gold | bronze | 1.74, 1.73, 1.73 |

The T12 naive sits 0.13-0.14 above the 1.6 limit, so it is mid-tier by the required 0.08 margin (its four 32 x 32 x 16 configs differ only in warps and stages).

Bug variants: 41 scratchpad files (14 T10, 13 T11, 14 T12) and 16 reviewer solution attempts from `$S/b3r/wsB` were run through `pz.py check`; none was Accepted. The 41: T10 7 Wrong Answer, 2 Rule Violated, 4 Compile Error, 1 Runtime Error; T11 11 Wrong Answer, 2 Compile Error; T12 10 Wrong Answer, 3 Runtime Error, 1 Compile Error. The 16 reviewer files: 7 Wrong Answer, 8 Rule Violated, 1 Compile Error. The nine mistake files are non-Accepted and their verdicts are recorded in `data.json`.

"The code you need" still prints a skeleton, not the answer. The fraction of `solution.py` code lines (non-blank, non-comment, imports included) that appear verbatim is T10 4/22 = 0.18, T11 4/29 = 0.14 and T12 3/35 = 0.09.

Checks after the last edit: `pz.py verify --track triton` three runs, exit 0 each, same tiers; `pz.py lint-lessons --track triton --compile` 16 lessons, 0 failing, exit 0; `pz.py lint-lessons --compile` 23 lessons, 0 failing, exit 0; `python3 -m unittest discover -s tests` 77 tests OK, exit 0; `tests/browser_lessons.py --port 8144 --cdp-port 9352 --shots .../shots_fix3 --only t10,t11,t12 --skip-runs` 530 checks, 0 failed, exit 0.

Cold-reader items fixed: the TF32/`ieee`/tensor-core contradiction, the "See it" 2 x 2 sketch now labelled as a mask-free sketch, row-major defined, test triples labelled M×N×K, atol/rtol explained, `tl.program_id(0)` required by the rule stated, T10's tile wording, T11's axis contradiction and skeleton, the six-stride order shown in the launch comment, the naive-tile wording, `"ieee"` explained in the T11 rule, T12's `min`, `META`, config table, rounds protocol, grid requirement, `copy_` quote and the CUDA panel sentence split. Skipped with reasons: a perf below 100 is not a lesson bug (the GPU was shared); the T12 gold/silver/bronze thresholds are not restated because the checker prints the tier; the `[[term]]` preamble is skipped because the app renders the link as a popover; T10's minor "which test shape the quotes come from" nit is skipped to stay inside the 600-word limit (the quotes are 16 x 16 x 16 and the page shows the shape in the checker output).

### Phase T2 batch 4 review fixes (T13-T16, 2026-11-12)

Fixed the adversarial review's 18 findings and the four cold-reader reports in `puzzles_triton/t13_histogram`, `t14_softmax`, `t15_layernorm` and `t16_attention`, plus `learning/measure/triton/bench.py`, `learning/measure/measure_triton.py` and four extra/moved mistake files. No checker, web, tests or other puzzle file was edited.

How several perf events are scored. `check_triton` does not combine times. It loops over every `perf` event the test registered, looks up the reference harness run with the same event name (`triton_reference_perf`, median of 3 harness runs), computes `ratio = your_ms / ref_ms`, maps it through `perf_tier` (<=1.15 gold 1.0, <=1.6 silver 0.75, <=2.5 bronze 0.5, <=5.0 slow 0.25, else 0) and sets `perf_frac = sum(fracs) / len(fracs)`. The perf score is `30 * perf_frac`. T13 now registers two timed tests, uniform and skewed, so each is scored against the reference on the same input and the two fractions are averaged. p21's "the timing score averages the two timed runs" is therefore true for Triton too.

T13, redesigned around privatization. `solution.py` is now the private-count kernel: each program loads BLOCK_SIZE bytes, builds a BLOCK_SIZE x 256 one-hot tile against `tl.arange(0, 256)` masked by the tail mask, sums down the columns, and does one `tl.atomic_add` per bin. `naive.py` is the old one-atomic-per-byte kernel (block 1024). `meta.json` gained `{"kind": "atomic_writes_only", "ptrs": ["bins_ptr"], "desc": "Every write to bins is a tl.atomic_add"}`, so the dummy-atomic-plus-stores exploit is now Rule Violated (the review's `t13_no_atomic_count.py` scores 42/100 and is not Accepted). `test.py` registers both 1<<26 runs as timed tests and rebalanced points to 8/10/10/7/7/8 = 50. Bench and data now measure `naive_uniform`, `naive_skewed`, `private64/128/256_uniform/skewed`. Measured over 67108864 bytes: naive 15.1109 ms uniform and 30.208 ms skewed; private block 64 9.8776 ms, 128 5.0166 ms, 256 4.9788 ms uniform; private256 4.9788/4.969 ms. The reference is block 256 (fastest honest block). The lesson tells the race -> atomic -> contention -> privatization story, fixes "tail lanes add to bins that no byte named" (they add to bin 0), explains that the two timed runs are the perf measurement, gives the launch line and "bins is updated in place", and says 13.5 GB/s is the atomic merge, not the reads.

T14. `ATOL = 4.0 * REF_MAX` with `REF_MAX = 2.980e-8`. The lesson now says `-inf` is robust because it never wins against a finite score, `-1e38` happens to pass these ranges, and `other=0.0` fails only when `exp` underflows (the `[-300, -200]` test). The CUDA panel says Triton writes the reduction but the generated code still uses warp shuffles and a small shared-memory tree across warps. It adds BLOCK_SIZE = element slots not threads, no row mask because the grid is exactly rows, `n_rows` unused, the launch line, row-major index, allowed imports, reference definition, perf rule, the positive memory sentence, "every tl.load and tl.store needs a mask", and the in-place output. Code comments fixed ("32 elements, one warp's worth, while the program has four warps"; "next power of two at least n_cols"). Cold-reader items 13 (broader torch rule) and 10 (rtol) were also folded in. Prose 600 words, no warnings.

T15. `ATOL = 4.0 * REF_MAX` with `REF_MAX = 4.768e-7`. Added `3 x 1000` with values in `[-2.5, 2.5]`; the review's `t15_largevar_eps.py` is now Wrong Answer (max error 4.29153e-6) and is stored as a fourth mistake. "Three passes" everywhere (`meta` summary, concepts, lesson, CUDA panel). Biased variance is defined at first use; weight and bias are defined in bold; the row-major formula `r * cols + j` is shown; "the same mask is reused for the loads and store in the output pass"; "a loop with BLOCK_SIZE = 32"; the reference is named; "unbiased changes every output" became "for a row with non-zero variance; a constant row is unchanged". Memory sentence and masks fixed. Prose 600 words, no warnings. The glossary entries for weight/bias were not added: adding them to `learning/glossary.json` would make plain uses in other standard-2 lessons fail the glossary lint; the lesson defines them in bold instead.

T16. Removed `except: ["torch.empty"]`, so the launch function allocates nothing. The old full-matrix `naive.py` moved to `learning/measure/triton/mistakes/t16_attention/full_matrix.py`; it is now Rule Violated ("line 64: torch.empty is not allowed here."). The new `naive.py` is a legal online kernel with 16 x 16 blocks, measured at 1.67x the reference in `data.json` and 1.81x in the checker (bronze). Added the stale-maximum test: n = 128, d = 16, q all ones, K zeros then 100 (scores 0 then 400); the review's `t16_stale_max.py` is now Wrong Answer (42/100, 8 test points lost). The step-kernel visual now has 10 steps: `l_i` and `acc` on their own lines, the final step on the `out = acc / l_i` line, `alpha = 0` after the first block, and the four toy V rows shown so every acc can be reproduced by hand. Its numbers come from `bench.py attention`'s `online` entry in `data.json` (the component cannot bind data, so the same values are written into the JSON). The lesson states m_i/l_i shapes [BLOCK_M], acc/out [BLOCK_M, BLOCK_D], uses `qk` throughout, states `other=0.0` for Q, K and V and why, says n is the sequence length, fixes the BLOCK_D claim (16 is the smallest head size tested; an 8x8x8 dot with K>=8 compiles), fixes the skip-block wording ("partial or full; n = 1 and 17 lose the only block"), shows the strides/scale launch pattern and that `math.sqrt` is refused, and gives the perf/layout note. Prose 600 words, no warnings.

All four lessons now have the positive memory sentence plus the four things not covered, with "writes that land beyond a guard zone, skipping over it"; all list "every tl.load and tl.store needs a mask"; all have `ATOL = 4.0 * REF_MAX` in the tests.

Bug variants. Every file in `$S/b4r/wsB/t13_*.py`-`t16_*.py` (25 files, skipping `t13_bench.py`, `triton_probe.py`, `dot_shapes.py`) and the five cold-reader `attempt*.py` files were re-run through `pz.py check --track triton` one at a time. Non-Accepted: t13 first_block, floor_grid, no_atomic_mask, private64 (missing tail mask!), wrong_bin all Wrong Answer; t13 no_atomic_count Rule Violated (42); t14 clamp80, fp16, half_scale, zero_max all Wrong Answer; t15 block_div, eps_outside, largevar_eps, unbiased, unmasked all Wrong Answer; t16 naive full matrix Rule Violated (42), no_rescale/no_scale_d16/skip_last/stale_max Wrong Answer, one_block/one_block1 Runtime Error (shared-memory limit). Accepted correct ones: t13 private128 100 gold,gold; t14 neg1e38 100 gold; cold readers t13 attempt1 74 slow,very slow (the old one-atomic kernel, a legal slower answer), t14 attempt1 100 gold, t15 attempt1 100 gold, t16 attempt2 100 gold. t16 attempt1 is Rule Violated (39, `math.sqrt`) and is the cold reader's failed attempt, not a pass.

Mistake files. All 15 files under `learning/measure/triton/mistakes/t13..t16` are non-Accepted and their verdicts match `data.json`: T13 load_store_race / wrong_bin / plain_store_count Wrong Answer and torch_cheat Rule Violated; T14 no_max_shift / max_starts_at_zero Wrong Answer and torch_cheat Rule Violated; T15 divide_by_block / unmasked_variance / unbiased_variance / largevar_eps Wrong Answer; T16 no_max_shift / tf32_dot / skip_last_key_block Wrong Answer and full_matrix Rule Violated. The lessons quote exactly the three messages each one names.

`pz.py verify --track triton`, three final runs, exit 0 each, identical tiers:

| puzzle | solution | naive tier | naive ratios (3 runs) |
|---|---|---|---|
| T13 | 100, gold,gold | slow,very slow | 3.03/6.05, 2.99/6.02, 3.01/6.05 |
| T14 | 100, gold | silver | 1.41, 1.41, 1.40 |
| T15 | 100, gold | silver | 1.36, 1.35, 1.35 |
| T16 | 100, gold | bronze | 1.81, 1.81, 1.80 |

Solution ratios were T13 1.00/1.00, 1.00/1.00, 1.00/1.00; T14 0.99, 0.99, 0.99; T15 1.01, 1.00, 1.01; T16 1.00, 0.99, 1.00. T01-T12 tiers were unchanged.

T13's naive cannot be mid-tier with the mandated designs. The one-atomic-per-byte kernel is 3.0x the private reference on uniform bytes (slow, 0.25) and 6.0x on skewed bytes (very slow, 0). The uniform ratio is 0.49-0.53 above the 2.5 limit, so it clears the 0.08 margin, but it is not silver/bronze. To make the uniform event silver, the reference would have to be deliberately slowed to block 64 (9.88 ms): that gives 1.52x/3.06x and misses the 1.6 boundary by 0.01, and it contradicts "pick the best honest block". The T13 numbers above are with the honest block 256.

"The code you need" is a skeleton, not the answer. Fraction of `solution.py` code lines (non-blank, non-comment, imports included) that appear verbatim in the lesson: T13 7/15 = 0.47, T14 7/16 = 0.44, T15 9/35 = 0.26, T16 11/43 = 0.26 (with comments 0.35, 0.35, 0.24, 0.24). All are under half.

Checks after the last edit: `pz.py verify --track triton` three runs, exit 0 each, same tiers; `pz.py lint-lessons --track triton --compile` 16 lessons, 0 failing, exit 0 (T13-T16 print no warnings); `pz.py lint-lessons --compile` (CUDA) 23 lessons, 0 failing, exit 0; `python3 -m unittest discover -s tests` 79 tests OK, exit 0; `tests/browser_lessons.py --port 8145 --cdp-port 9353 --shots .../shots_fix4 --only t13,t14,t15,t16 --skip-runs` 1273 checks, 0 failed, exit 0.

Skipped cold-reader items and other notes: T15 cold item 8 (perf guidance) is answered by the chart and "the reference holds the whole row" sentence; item 11 (viz JSON `threads: 3, blockSize: 4`) is correct in the renderer and `web/viz/` is out of scope; item 12 (`n_rows` unused) is left because the signature is kept consistent with the other row kernels and the idea says one program per row. T16's lesson no longer claims "66 SM"; the SM count was not stored in `data.json`. The old T13 reference is not in `mistakes/` because it is correct and would be Accepted; it is `naive.py` and the `naive_*` bench series. `t13_private64.py` in `wsB` is not correct: its one-hot tile omits the tail mask and it is Wrong Answer at size 100; our solution masks the tile. `t13_no_atomic_count.py` is Wrong Answer rather than Rule Violated because the verdict order puts Wrong Answer first when a test also fails; its output shows the `atomic_writes_only` rule firing as well.

### Orchestrator check of the T2 batch 4 fixes (2026-11-12)
- Checker: new rule kind `atomic_writes_only` (T13: every write to bins_ptr is tl.atomic_add); `@tensor_methods` now covers new_empty/new_zeros/new_ones/new_full/new_tensor. Unit tests added.
- Re-ran verify, unittest (79 OK), both lints, the browser test for t13-t16 and the reviewer's cheat files myself: results match the fix report.
- T16 stale-maximum test renamed so it does not assume a key block size; T13 lesson: corrected the `mask[:, None]` sentence and dropped a leftover line about `bins_ptr + values`.
- T13 naive (one atomic per byte) is slow / very slow (about 3x / 6x the private reference), like CUDA p21; accepted as honest.

## Phase A1.1-A1.2 (2026-11-12/13)

Status: done for the export/cache and driver/language layers; A1.3 (triage + 12-problem pilot content) and A1.4 (API/UI) are not in this batch.

### What was built
- `arena_engine/gen_cuda.py`: `generate(..., export=True)` emits the **same** Case/generators/reference.h/oracle/arena_compare code with an export branch. It writes `tests/<NNN>/{test.json,test.case}` plus raw `.bin` inputs/expected, and has a `--check <test dir>` mode that loads a Python driver's `*_got.bin` files, rebuilds the same `Case`, runs the same C++ `arena_compare` / `check_<out>` / `expect_close` code and prints one `@@CHECK {"checks":[...]}` line. The normal `generate(...)` output is byte-identical to the original for all 100 kernel problems (`compare_cuda.py`: 100 checked, 0 mismatches, exit 0).
- `arena_engine/cache.py` (new): `export_key` (reference.h + canonical meta.json + gen_cuda.py + harness.cuh + cuda/solution.cu when an oracle is needed + format + arch + GPU name), `ensure_manifest`, `export_one`, `cleanup_runtime`, `prune`. Cache root `build/arena-cache/<slug>/<key>/`; per-test 256 MiB threshold; larger tests are header-only (`source: runtime`) and are generated lazily by the driver with `--only NAME --force`, then deleted in a `finally`.
- `checker/harness_arena_triton.py` (new): loads `manifest.json`, builds `harness_triton.Buf` tensors with guard zones, calls `user.solve(*args)` in `problem.params` order, writes `*_got.bin`, invokes the C++ check mode, emits the same `device/plan/test/perf/fatal/stopped/done` events as `harness.cuh`, and treats guard damage as Wrong Answer. No Python expected-value implementation exists.
- `arena_engine/languages.py`: `triton` entry (`build_triton`, `run_triton`, `triton_arena_rules`, `triton_precheck`, `selftest_triton`, `perf_stamp`); `cuda_rules(problem, code)`; `build_cuda(..., tests=None, build_root=...)`.
- `arena_engine/judge.py`: CUDA oracle source is always `cuda/solution.cu`; `.cu` paths generalized by `ext`; `precheck`/`compile_error`; sanitizers skipped for a language with none; partial guard-zone memory card; `perf_for(lang)` (Triton unranked when no naive/`perf:false`); per-language progress under `<slug>.languages.<lang>` with the old top-level status kept.
- `arena_engine/spec.py`: `language_status`, `languages()` filter for `status: none`, `perf_for`, `timeout_for` (+20 s for Triton).
- `checker/system.py`: `require_arena("triton")` also requires nvcc (the shared exporter).
- `pz.py`: `arena verify --lang cuda|triton|all` (alias `--track`). `arena_cli.py` was not edited; the verify path lives in `pz.py`.
- Fixtures: `arena/problems/001-vector-add/triton/{starter,solution}.py` and `arena/problems/031-reduction-sum/triton/{starter,solution,naive}.py` (031 is the custom-check fixture, 001 the close-check fixture).
- Tests: `tests/test_arena_export.py` (7 CPU-only tests) and `tests/test_triton_arena.py` (2 GPU tests, skipped when the venv/nvcc is missing). `python3 -m unittest discover -s tests`: **88 tests, OK, exit 0**.

### Results (all commands with PZ_WORKSPACE and PZ_TRITON_CACHE set)
- CUDA driver byte-identical: `compare_cuda.py` → 100 checked, 0 mismatches, exit 0.
- `pz.py arena verify --lang cuda 1 31 40 59 51 58` → all OK, exit 0.
- `pz.py arena verify --lang triton 1 31` twice → OK twice, exit 0 both times. `sol=0.52ms` for vector-add (perf unranked) and `sol=0.274ms gold, naive=5.73ms very slow` for reduction-sum. Triton starters are Wrong Answer; the six `broken/*.py` variants (wrong value, off-by-one tail, writes past the end for each fixture) are all Wrong Answer (`check_broken.py` exit 0).
- Parity: Triton vs CUDA example test events have identical names, points, params and check fields for both fixtures (`parity.py` exit 0; JSONs `parity_{1,31}_{cuda,triton}.json`).
- Cache: vector-add 16.0 MB on disk, 12.0 MB cached, 300 MB marked runtime; after submit runtime test 5's directory is absent (`cache_report.py` exit 0). reduction-sum 164.4 MB cached, no runtime tests.
- `python3 pz.py verify` (23 CUDA puzzles) exit 0; `python3 pz.py verify --track triton` (16 puzzles) exit 0.

### Deliberate deviations / not done in this batch
- Custom checks are **not** ported to Python (DECISIONS 1): `--check` is the only implementation; the driver never compares values itself. `selftest_triton` writes each meta example's `expect` as `*_got.bin` and asks the same C++ check mode, so `reference.h` remains the only oracle.
- No Triton cross-oracle CPU-vs-GPU check in A1.2; the exporter uses the official `cuda/solution.cu` for GPU-oracle tests and records `oracle:"gpu"`, and CUDA verify still runs `--cross-oracle`.
- `meta.json` triage fields were **not** added (A1.3 owns them; DECISIONS 5 uses `triage.json` as the source). Until then `pz.py arena verify --lang triton` warns when `triton/` files exist without `meta.languages` and skips untriaged problems; `none` status is already honoured by `Problem.languages()`.
- Only 001 and 031 have Triton files; the 12-problem pilot content, `docs`/UI changes and the API fields are A1.3/A1.4.
## Phase A1.1-A1.2 review fixes (2026-11-13)

Status: fixed the review findings that are in scope. A1.3/A1.4 items stay deferred.

**Threat model (binding, documented in `checker/harness_arena_triton.py`).** This
is a local learning app, not a sandbox. User code runs in the driver process with
the owner's uid. It can import `pz`, read `PZ_NONCE`, read the cache or a
reference solution it can derive a path to, monkeypatch `pz.emit`/`pz.bench`, or
print fake events. Those are documented limits, not bugs: a cheater only cheats
themselves and a CUDA submission has the same power. We keep the nonce (it keeps
a stray print or another process from being mistaken for an event) and we no
longer pass the problem directory to the child. Real isolation would need a
separate uid/container, which this project deliberately does not use.

### Findings
| # | Status | What changed |
|---:|---|---|
| 1 | fixed | `judge` takes the expected test list from the resolved meta/custom tests, requires the child's plan to equal it, requires a result for every expected test, rejects extra/duplicate/malformed test events, recomputes `passed` from checks, and makes missing tests / an empty plan a Runtime Error. A stopped run with a real failure stays Wrong Answer. |
| 2 | limit | In-process nonce/emitter access is documented, not sandboxed. The nonce is kept; the child no longer gets `--problem-dir`. |
| 3 | limit + cheap fixes | Writable cache/check-binary is the same trust boundary as CUDA; documented. Cheap fixes: output files are unlinked before writing (no symlink following), the child gets only cache/user/export paths, and cache validation checks schema/sizes. Full uid isolation is out of scope. |
| 4 | fixed | `--problem-dir` removed from the harness, `run_triton` and the artifact. |
| 5 | limit | AST rules remain a guard rail; see the threat-model paragraph. |
| 6 | limit | Perf is still measured in the user process; a ranked problem now cannot be Accepted without a finite benchmark row and a computed tier, so the cheapest bypass is closed. |
| 7 | fixed | `judge` requires every expected bench row with a finite positive `ms` for a ranked problem; otherwise Runtime Error and no solved status. |
| 8 | fixed | `verify_problem` requires `tier == "gold"` (and a tier, not `None`) when the problem is ranked; `approach_perf` failure is BAD. |
| 9 | fixed | Cache key includes `arena_engine/spec.py`, `arena_engine/cache.py`, the max-bytes threshold, `gen_cuda.py` (export template), nvcc version, arch, GPU and tests. `EXPORT_FORMAT` is bumped to `arena-export-2`. |
| 10 | fixed | Runtime cleanup keeps `test.json`/`test.case` and deletes only `.bin` files; the next `ensure_manifest` is a hit. Materialization is chosen from the trusted manifest `source`, not a header flag. |
| 11 | fixed | `ensure_manifest` validates schema/key/test names, every header, `test.case`, cached `.bin` existence and sizes, and manifest byte totals; the exporter writes `tests/NNN.tmp` and renames atomically; stale `.tmp` dirs are removed. |
| 12 | fixed | `fcntl.flock` per cache key for export/cleanup, atomic manifest write via `os.replace`, prune skips a key whose lock is held or that is current; `build_cuda` also takes a per-build lock. |
| 13 | fixed | Every submission gets a fresh `build/arena-triton/<slug>/<key>/users/run-*/your_code.py`, deleted in `run_triton`'s `finally`. |
| 14 | fixed | `run_triton` cleans up in `finally` and uses the trusted in-memory manifest, not a reloaded one. |
| 15 | fixed | `runner.parse_harness_output` validates every event object/type/field, rejects malformed JSON/list events, duplicate plan/test/perf names, non-finite/zero perf `ms`, and caps event size/count. `judge` turns `malformed` into Runtime Error. |
| 16 | fixed | `runner._run` reads both streams through one pipe with a hard 16 MiB cap, kills the child when exceeded, and appends "(output truncated)"; display truncation stays 64 KiB. |
| 17 | fixed | inout buffers now use the output canary (`Buf(host=..., out=True)`); input-unchanged checks were **not** added, matching CUDA arena. The memory card text now lists only output/inout guard zones, not input checks. |
| 18 | deferred | Rendering `res.memory` and the Triton running text is A1.4 UI work; the JSON text is corrected here. |
| 19 | fixed | Progress migration only runs for a pre-existing problem entry with attempts; a first Triton submission creates `languages.triton` only. Top-level `best_ms`/`best_tier` stay CUDA-only. |
| 20 | fixed | `arena_api._require_runnable` and `arena_cli.main` call `system.require_arena`, so a missing venv/nvcc is a 409 with the reference message. |
| 21 | deferred | The `meta.languages` triage block is A1.3; missing meta still warns. |
| 22 | fixed | Triton perf stamp includes torch/triton versions, `gen_cuda.py`, `spec.py`, `cache.py`, `judge.py` and the harnesses. CUDA `_perf_key` is byte-for-byte the old key (no appended stamp). |
| 23 | deferred | `?lang=` editorial is A1.4 UI/API work. |
| 24 | fixed | Duplicate custom-test names get a ` #N` suffix (reserving room for the suffix), so a failing case cannot hide. |
| 25 | fixed | New tests patch `cache.ARENA_CACHE`, `cache.ARENA_TRITON_BUILD`, `languages.ARENA_TRITON_BUILD` and `judge.PERF_FILE` to temp dirs; build roots are temp. |
| 26 | fixed | Cache deletion is retried only on a trusted `cache_error` event emitted by the driver for a Triton runtime exception, never on a user print. |
| 27 | fixed | CUDA perf keys are unchanged; raw perf rows use the same stripped `compare_perf` shape. |
| 28 | fixed | `selftest_triton` uses 180 s, the same as `CHECK_TIMEOUT`. |
| 29 | deferred | Running-text wording is A1.4 UI work. |
| 30 | noted | CUDA byte-identical and the six/full CUDA verify are the non-regression gate. |

### Verification after the review fixes (measured)
- `python3 $S/compare_cuda.py` → 100 checked, 0 mismatches, exit 0.
- `python3 pz.py arena verify --lang cuda` (full, 120 problems) → 120 OK, 0 BAD, exit 0. The five perf:false CUDA problems (015, 024, 101, 102, 104) and all program/design problems pass; 094/095/100 now finish their `--selftest` output under the 16 MiB raw cap.
- `python3 pz.py arena verify --lang triton 1 31` twice → exit 0 both times: vector-add `sol=0.52ms`, reduction-sum `sol=0.275ms gold`, `naive=5.73ms very slow`.
- Forgery-free regressions: empty plan, partial plan, malformed event, ranked run without a bench, and duplicate custom names are Runtime Error / distinct in `tests/test_arena_judge.py` (7 tests, exit 0). `tests/test_arena_export.py` adds the C++ check mutation, event cap, runtime cache-hit and concurrent double-export tests (12 tests, exit 0). The runtime cache-hit script reports first `cached:false`, second `cached:true`, runtime header present, 0 bins (`cache_hit_report.py` exit 0).
- Cache after a submit: vector-add 12.0 MB cached + 300 MB runtime header-only; reduction-sum 164.4 MB cached. Runtime payload is deleted, `test.json`/`test.case` remain.
- `python3 -m unittest discover -s tests` → 101 tests, OK, exit 0.
- `python3 pz.py verify` → 23 OK, exit 0; `python3 pz.py verify --track triton` → 16 OK, exit 0.
## Phase A1.3 triage and pilot (2026-11-13)

Status: complete. Every kernel problem carries a `languages` triage block; 12
problems have a Triton starter, solution and (where ranked) an honest naive;
wrong variants are rejected; `arena verify --lang triton` reports
OK/BAD/SKIP/MISSING and has `--strict`.

### Triage

`$S/triage.json` is the source of truth (100 kernel entries). With the binding
change in `DECISIONS.md` item 5, `matrix-transpose` and `nchw-to-nhwc` become
`adapted` with the shared reason "The task works in Triton as a 2D block
load/store; the shared-memory bank-conflict trick is CUDA-only." That leaves:

| status | count |
|---|---:|
| full | 70 |
| adapted | 27 |
| none | 3 (`int8-gemm`, `tensor-core-gemm`, `moe-dispatch`) |

The prompt said "5 none"; 5 is the raw triage count before the two binding
overrides, so the 3 above are the expected final SKIP count. Every kernel
`meta.json` now ends with:

```json
"languages": {
  "cuda": {"status": "full"},
  "triton": {"status": "full", "reason": "one line", "note": "optional", "perf": false}
}
```

`note` is the triage note and is inside `languages.triton` on purpose: the
CUDA perf key strips the whole `languages` object, so a top-level note would
change every CUDA timing. 74 problems have a note. `perf` is present only on
the 12 pilot problems (10 `true`, 2 `false`); `masked_memory` is not added.
Program/design problems have no `languages` block. The block was spliced in
before the final brace, so each file keeps its own indentation and final-
newline style; only `languages` was added.

**CUDA key proof.** `judge._perf_key` hashes `meta` with `languages` removed
for CUDA. All 100 CUDA perf keys equal the snapshot taken before A1.3
(`cuda_perf_keys_before.json`), `tests/test_arena_judge.py` compares a key
with and without the block, and `compare_cuda.py` prints 0 mismatches. CUDA
build keys never hashed meta; the only other meta hash is the Triton export
cache key, which is allowed (and must change when triage changes).

### Verify behaviour

`_triton_triage` classifies each kernel problem: `none` -> `SKIP` with its
reason, `full`/`adapted` with no Triton files -> `MISSING` (counted
separately, exit code unchanged), otherwise `verify`. The summary prints
`OK/BAD/SKIP/MISSING`; `--strict` makes every MISSING a failure (exit 1). A
problem with a starter but no solution is still verified, so it is `BAD` with
"solution.py missing" rather than silently MISSING. `tests/test_arena_verify.py`
checks the classification over all 100 problems, the summary, and the CLI
exit codes with and without `--strict`.

### Pilot

Every solution is a real `@triton.jit` implementation, uses only the allowed
torch allocations for scratch, and is Accepted. The naive exists only for a
ranked problem; it is a plausible slower algorithm (not a sleep) and its top
comment says why it is slower. Times and ratios are from two consecutive
verify runs; the tier was identical in both.

| problem | perf | solution (run 1 / run 2) | naive (run 1 / run 2) | naive ratio (run 1 / run 2) | tier |
|---|---|---|---:|---:|---:|---|
| 001 vector-add | false | 0.517 / 0.518 ms | - | - | - |
| 010 matrix-addition | false | 0.540 / 0.539 ms | - | - | - |
| 031 reduction-sum | true | 0.276 / 0.274 ms | 0.863 / 0.861 ms | 3.13 / 3.14 | slow |
| 040 histogram | true | 0.433 / 0.433 ms | 0.628 / 0.625 ms | 1.45 / 1.44 | silver |
| 042 segmented-prefix-sum | true | 2.770 / 2.787 ms | 7.365 / 7.497 ms | 2.66 / 2.69 | slow |
| 043 stream-compaction | true | 1.757 / 1.755 ms | 5.702 / 5.690 ms | 3.25 / 3.24 | slow |
| 047 top-k | true | 2.059 / 2.046 ms | 5.418 / 5.371 ms | 2.63 / 2.63 | slow |
| 048 gemm | true | 1.174 / 1.131 ms | 3.344 / 3.278 ms | 2.85 / 2.90 | slow |
| 051 spmv-csr | true | 2.375 / 2.341 ms | 6.537 / 6.468 ms | 2.75 / 2.76 | slow |
| 058 embedding-lookup | true | 0.882 / 0.876 ms | 1.165 / 1.163 ms | 1.32 / 1.33 | silver |
| 059 scatter-add | true | 1.883 / 1.893 ms | 2.468 / 2.468 ms | 1.31 / 1.30 | silver |
| 065 quantize-int8 | true | 0.758 / 0.761 ms | 1.022 / 1.027 ms | 1.35 / 1.35 | silver |

The closest tier boundary is 047 top-k (2.63 against the 2.5 limit, 0.13
away) and 042 (2.66-2.69, 0.16-0.19 away); all others are further. No ranked
problem had to fall back to `"perf": false`: 001 and 010 are unranked because
CUDA does not rank them.

Naive mechanisms: 031 uses 64-element blocks with one atomic per program;
040 merges one block histogram per 1024 elements instead of one per program;
042/043 use 256-element tiles (4x more summaries for the single-program carry
pass); 047 sorts 64-element tiles; 048 uses 16x16 tiles with a 32-deep K step;
051 accumulates one scalar at a time; 058 treats the output as a flat array in
64-element blocks; 059 processes 32 updates per loop iteration; 065 uses a
separate flat quantization pass with `i // N` and `i % N`. All are correct;
none is an artificial delay.

Starter docstrings state the tensor dtypes/shapes, scalar arguments and the
Triton rules. Every starter launches a kernel, compiles, and is non-Accepted
(verify checks this).

### Bug variants (in `$S/a13_bugs/`, not in the repo)

24 variants, 2 per pilot, all submitted with
`pz.py arena submit <id> --lang triton --file ...`; **0 Accepted**.

| problem | variant | verdict | first message |
|---|---|---|---|
| 001-vector-add | `no_mask.py` | Wrong Answer | FAIL Example 1 |
| 001-vector-add | `off_by_one.py` | Wrong Answer | FAIL Example 1 |
| 010-matrix-addition | `no_row_mask.py` | Wrong Answer | FAIL Example 1 (2 x 3) |
| 010-matrix-addition | `wrong_stride.py` | Wrong Answer | FAIL Example 1 (2 x 3) |
| 031-reduction-sum | `drop_last.py` | Wrong Answer | FAIL Example 1 |
| 031-reduction-sum | `skip_partial.py` | Wrong Answer | FAIL Example 1 |
| 040-histogram | `bin0_plus_one.py` | Wrong Answer | FAIL Example 1 |
| 040-histogram | `plain_store.py` | Wrong Answer | FAIL N = 100,003, B = 1024 |
| 042-segmented-prefix-sum | `carry_always.py` | Wrong Answer | FAIL N = 2048 |
| 042-segmented-prefix-sum | `no_carry.py` | Wrong Answer | FAIL N = 2048 |
| 043-stream-compaction | `count_zero.py` | Wrong Answer | FAIL Example 1 |
| 043-stream-compaction | `wrong_positions.py` | Wrong Answer | FAIL N = 2048 (a typical tile size) |
| 047-top-k | `ascending.py` | Wrong Answer | FAIL Example 1 |
| 047-top-k | `first_chunk_only.py` | Wrong Answer | FAIL k = N = 64 |
| 048-gemm | `ignore_beta.py` | Wrong Answer | FAIL Example 1 (2 x 2 x 2, alpha = 2, beta = 1) |
| 048-gemm | `tf32.py` | Wrong Answer | FAIL K = 5 (shorter than one k tile) |
| 051-spmv-csr | `empty_is_one.py` | Wrong Answer | FAIL Example 2 (an empty row) |
| 051-spmv-csr | `first_block_only.py` | Wrong Answer | FAIL M = 100,000, N = 65,536 (a few very long rows) |
| 058-embedding-lookup | `read_padding.py` | Wrong Answer | FAIL Example 1 (a repeated id and a padding id) |
| 058-embedding-lookup | `wrong_stride.py` | Wrong Answer | FAIL Example 1 (a repeated id and a padding id) |
| 059-scatter-add | `plain_store.py` | Wrong Answer | FAIL Example 1 (index 1 appears twice; out starts at zero) |
| 059-scatter-add | `zero_first.py` | Wrong Answer | FAIL Example 2 (the update ADDS to what is already in out) |
| 065-quantize-int8 | `round_away.py` | Wrong Answer | FAIL Example 1 (absmax 127: scale 1, ties go to the even integer) |
| 065-quantize-int8 | `truncate.py` | Wrong Answer | FAIL Example 1 (absmax 127: scale 1, ties go to the even integer) |

The first submit of 058 `wrong_stride.py` was a Compile Error (it used the
kernel's undefined `V`); it was rewritten to use the wrong stride `D + 1` and
then correctly failed as a Wrong Answer.

### Checks (after the last edit)

- `python3 $S/compare_cuda.py` -> 100 checked, 0 mismatches, exit 0.
- `python3 pz.py arena verify --lang triton 1 10 31 40 42 43 47 48 51 58 59 65`
  twice -> 12 OK both runs, identical tiers (table above), exit 0.
- `python3 pz.py arena verify --lang triton` -> `Summary: OK 12  BAD 0  SKIP 3
  MISSING 85`, exit 0.
- `python3 pz.py arena verify --lang cuda` (full, 120) -> `Summary: OK 120  BAD 0  SKIP 0  MISSING 0`, exit 0.
- `python3 -m unittest discover -s tests` -> 109 tests OK, exit 0.
- `python3 pz.py verify` -> 23 OK, exit 0; `python3 pz.py verify --track triton`
  -> 16 OK, exit 0.
- `pz.py arena verify --lang triton 2 --strict` exits 1 (MISSING 1); without
  `--strict` it exits 0. This is also in `tests/test_arena_verify.py`.
## Phase A1.4 API and UI (2026-11-13)

Status: complete. The API exposes per-language triage/progress, the editor keeps
CUDA and Triton code separate, the list has a language filter and per-language
solved badges, and the arena renders the partial memory card. Findings 18, 23
and 29 are fixed.

### API (`arena_api.py`, `server.py`, `arena_engine/judge.py`)

- `_summary` now also returns `language_status` (`cuda`/`triton`), `solved_languages`
  and `best_by_language` (`{lang: {ms, tier}}`). Legacy progress without
  `languages` is read as CUDA, so old files keep working. The top-level
  `status`/`best_ms`/`best_tier` are unchanged.
- `problem_payload` returns per-language objects with `status`, `reason`,
  `note`, `solved`, `perf` and `available`; `progress_languages` and
  `language_notes` are new. A kernel where Triton is `none` or whose files are
  missing (A2) gets a disabled `triton` entry so the picker can say "CUDA only"
  or "coming soon"; `starters`/`code` only contain runnable languages.
- `editorial(slug, lang)` now returns `language` and `language_note` (from
  `triton/notes.md`, else the triage note/reason). `server.py` passes the parsed
  query string, so `?lang=triton` is honoured (finding 23).
- `_lang` rejects a triage-`none` language with a 400 that includes the triage
  reason, rejects every non-CUDA language on program/design problems with a
  clear 400, and rejects a `full`/`adapted` language whose files are not there
  yet with a "not available yet" 400. `require_arena` still returns 409 when
  the machine cannot run the language. `handle_post` maps `spec.SpecError` to a
  400 for save/reset/run/submit/benchmark. `judge.judge` has the same clear
  program/design message.

### UI (`web/arena_*.js`, `web/config.js`, `web/arena.css`)

- Problem page: the language picker shows `✔` for a solved language, `adapted`
  for an adapted language, and a disabled `coming soon`/`CUDA only` entry when
  the language is not runnable; the note line under the toolbar shows the
  adapted reason or Triton note (empty for CUDA, so CUDA pages look unchanged).
  Switching languages saves the current file first, reloads the per-language
  code/starter, changes the editor mode and reloads the per-language editorial
  and solutions (`?lang=`). A disabled language cannot be selected.
- List page: a `Language` filter (CUDA/Triton) and a `Languages` column with
  per-language solved badges from `solved_languages`; the filter only keeps
  problems whose runnable `languages` include the chosen one, so A2's
  not-yet-written files stay hidden.
- Editorial/code cards highlight with `highlightCode(code, A.lang)` (Python for
  Triton); the editorial prepends `language_note`; submission code highlights
  with the submission's own language.
- Verdict: `res.memory` is rendered by the shared `memorySection` as a
  "Memory check (partial)" card with its checked/not-checked lists (finding
  18); the arena expands it so the lists are visible. Triton running text says
  it starts a Python process and has no compute-sanitizer (finding 29); the
  Triton `Passed`/empty/Submit texts no longer promise sanitizers.
- After a submit the page updates `progress_languages[A.lang]` (solved /
  attempted), the language option's `✔`, and the top-level union status.

### Screenshots (own server, scratch workspace)

- Before: `$S/shots_a14/before/` — 12 files: `list`, `vector-add`,
  `histogram` at 1280/360 px, dark/light.
- After: `$S/shots_a14/after/` — the same 12 plus the Triton view of
  `vector-add` and `histogram` at 1280/360 px, dark/light (20 files).
- Browser-test shots: `$S/shots_a14/run/` (22, including the Triton submit and
  the expanded memory card); lesson regression shots: `$S/shots_a14/lessons_final/`.

### Tests

- `tests/test_tracks_api.py` gained: separate CUDA/Triton save files and both
  returned by the payload; per-language progress keys in `_summary` and
  `progress_languages`; `?lang=triton` editorial and its `language_note`; a
  `none` problem (`int8-gemm`) 400 for Triton Run/Submit with the reason; a
  program problem (`e2e-vector-add`) 400; a full-without-files (`saxpy`)
  disabled `coming soon` entry; the summary fields on every row.
- `tests/browser_arena.py` (new; `--port --cdp-port --shots --skip-runs`) starts
  its own server/Chrome with a scratch workspace. It loads `#/arena` and
  `#/arena/vector-add` at 1280/360 px in both themes, switches CUDA <-> Triton
  and checks the editor follows each saved file, checks the list filter and the
  two solved badges, checks the disabled coming-soon/CUDA-only options, runs the
  vector-add Triton solution (`Passed`), submits it (`Accepted`), and checks the
  expanded memory card/checked/not-checked lists, no JS errors and no sideways
  scrolling.

### Checks (exit codes)

- `python3 -m unittest discover -s tests` -> 116 tests OK, exit 0.
- `python3 tests/browser_arena.py --port 8150 --cdp-port 9360 --shots $S/shots_a14/run`
  -> 96 checks, 0 failed, exit 0.
- `python3 tests/browser_lessons.py --port 8151 --cdp-port 9361 --shots $S/shots_a14/lessons_final --skip-runs`
  -> 14184 checks, 0 failed, exit 0 (puzzle pages unaffected).
- `python3 pz.py arena verify --lang triton 1 40` -> 2 OK, exit 0.
- `python3 $S/compare_cuda.py` -> 100 checked, 0 mismatches, exit 0.
- Own server/Chrome: stopped; no listener on 8150/8151/9360/9361 and no
  `remote-debugging-port=9360/9361` process. The owner's server was not touched.

### Restart note

`arena_api.py`, `server.py` and `judge.py` are imported when `pz.py serve`
starts. The owner must restart their server once to get the new API payload
(the JS/CSS files are served live, but the new UI expects `available`,
`language_status`, `progress_languages`, `language_notes` and `?lang=`).
Until that restart, the new JS falls back to the old payload (`available` from
`starters`/`code`, `solved_languages` from the top-level `status`, no note
line), so the live app keeps working; the new fields and `?lang=` need the
restart.
## Phase A1.4 review fixes (2026-11-13)

Status: complete. Findings 18, 23 and 29 remain fixed; the review items on
CUDA page movement, spoiler notes, Triton requirements and the empty Languages
column are addressed. No `meta.json` was edited in this pass.

### 1. CUDA pages do not move

The empty note line was still displayed because `.editor-pane > .lang-note`
(display: block) came after `.lang-note:empty` at equal specificity. There is
now an explicit `.editor-pane > .lang-note:empty { display: none; }` after the
block rule. The note line is also only created/shown for an available
`adapted` language; `full`, `none` and missing languages have no note line, so
the editor starts at exactly the previous position.

The requirements replacement is also lazy: on a CUDA page the description DOM
is not touched at all. The original "Implementation requirements" nodes are
only detached when Triton is first selected and reinserted when CUDA returns.

Re-taken CUDA screenshots: `$S/shots_a14/after_fix/` (20 files, same set as
`after/`). Pixel diff before/after (stdlib PNG reader, RGBA, exact bytes):

| shot | differing pixels | where |
|---|---:|---|
| vector-add_1280_dark | 0 | – |
| vector-add_1280_light | 0 | – |
| vector-add_360_dark | 0 | – |
| vector-add_360_light | 0 | – |
| histogram_1280_dark | 0 | – |
| histogram_1280_light | 0 | – |
| histogram_360_dark | 0 | – |
| histogram_360_light | 432 (0.03%) | rows 3127-3130, x 44..151: the 4 px CodeMirror horizontal scrollbar at the bottom of the editor (no content/layout shift) |
| list_1280_dark | 98,067 (7.51%) | bbox (317,215)-(1276,1019): the new Language filter and Languages column (intended item 4) |
| list_1280_light | 98,058 (7.51%) | same |
| list_360_dark | 18,711 (0.58%) | bbox (12,688)-(320,795): the new Language filter controls; the Languages column is hidden at 360 px |
| list_360_light | 18,687 (0.58%) | same |

The reviewed `after/vector-add_1280_dark.png` shift is gone: the CUDA problem
pages are pixel-identical (0 px) in both 1280 shots and both vector-add 360
shots. The histogram 360-light difference is one scrollbar paint at the editor
bottom; the same page in dark theme and both 1280 shots are 0 px. The list-page
differences are the intended new filter/column, not a moved editor.

### 2. The note line is learner-facing, not a spoiler

- `problem_payload.languages[]` now has `learner_note`. It is built from the
  optional `meta.languages.triton.learner_note`; if an adapted problem has no
  override, the API uses “the task is the same; the CUDA-specific technique in
  the editorial does not apply.” No meta file was edited; the generic text is
  what the three adapted pilots show today.
- The problem-page note line shows only `"Adapted for Triton: " + learner_note`
  for an available adapted language. Full languages show nothing. `none` and
  missing languages show nothing; their disabled option says “CUDA only” /
  “coming soon” and its `title` carries the triage reason.
- The note line wraps (`white-space: normal`, no ellipsis) and uses the small
  muted secondary text style.
- The triage `reason` and `note` moved into the editorial: `editorial()` now
  returns `triton_notes: {reason, note}` (or `null` for CUDA), and the editorial
  prepends a “Triton notes” section inside the spoiler-gated editorial when
  Triton is selected. The `language_note` field remains for compatibility but
  is no longer used as the problem-page note line.

### 3. Triton-specific Implementation requirements

- Added `arena/problems/<pilot>/triton/requirements.md` for all 12 pilots.
  They say `solve(...)` is a Python function receiving torch CUDA tensors and
  Python ints, the answer must be computed by launched `@triton.jit` kernels,
  the host may allocate scratch with `torch.empty`/`torch.zeros` (and the exact
  other allocation constructors the arena rules allow), no host tensor math or
  other imports (`triton`, `torch`, `math` only), and list the problem-specific
  bullets from the CUDA list that still apply.
- `problem_payload.requirements` is `{"triton": "<md>"}` for kernel problems
  whose Triton triage is not `none`: the problem file when present, otherwise a
  generic list built from the arena rules (A2 will add the remaining files).
- The UI locates the “Implementation requirements” heading and replaces only
  its body when Triton is selected; CUDA returns to the original nodes. The
  replacement is lazy, so the CUDA page DOM is untouched until the first
  Triton selection.
- Tests: the API test checks all 12 files (no “C++ linkage”, contains “Python
  function”/`torch.empty`), the generic fallback for `saxpy`, the adapted
  learner note for `gemm`, and that `none` has no Triton requirements. The
  browser test checks that switching to Triton removes “C++ linkage” and
  switching back restores it.

### 4. List Languages column

The `Languages` column now shows small badges for the available languages:
CUDA always, Triton when its files exist, and a greyed “Triton soon” when the
triage is full/adapted but the A2 files are missing. Solved languages get the
`.solved` style and `✔`; attempted stays muted; `none` problems have no Triton
badge. The column is hidden at ≤700 px, so the 360 px page does not scroll
sideways. The list filter and the per-language badges were checked in the
browser test (`vector-add` has two solved badges, `saxpy` has “Triton soon”,
`int8-gemm` has no Triton badge).

### Checks (exit codes)

- `python3 -m unittest discover -s tests` -> 117 tests OK, exit 0.
- `python3 tests/browser_arena.py --port 8150 --cdp-port 9360 --shots $S/shots_a14/fix`
  -> 109 checks, 0 failed, 23 screenshots, exit 0.
- `python3 tests/browser_lessons.py --port 8151 --cdp-port 9361 --shots $S/shots_a14/lessons_fix --skip-runs`
  -> 14184 checks, 0 failed, exit 0.
- CUDA pixel diff above; `$S/shots_a14/after_fix/` has the same 20-file set as
  `after/` (12 CUDA + 8 Triton views).
- Own server/Chrome stopped; no listener on 8150/8151/9360/9361. The owner’s
  server was not touched.
## A1 review round 2 fixes (2026-11-13)

Status: complete. Findings 1, 4, 5, 6, 7, 8, 9, 10 and 11 are fixed; findings 2
and 3 are documented limits. The 12 pilots still verify and the 24 A1.3 wrong
variants are still non-Accepted.

### Finding 1 — host computation is now blocked (default arena rules)

`checker/triton_rules.py` gained four rule kinds that are used only by
`arena_engine/languages.py:triton_arena_rules`; the puzzle rule sets and the
existing kinds keep their behaviour.

- `host_methods`: in host code, `x.m(...)` where `x` is not a module is allowed
  only for `size`, `stride`, `numel`, `dim`, `element_size`, `is_contiguous`,
  `data_ptr`, `new_empty`, `new_zeros`. Kernel launches `k[grid](...)` are not
  method calls and stay allowed.
- `host_no_dunder`: no `x.__add__`, `x.__dict__`, ... anywhere in host code.
- `torch_cuda_calls`: only `synchronize`, `current_device`, `device_count`,
  `is_available`, `get_device_properties`, `current_stream` under
  `torch.cuda.*`; `torch.cuda.comm` and the rest are forbidden.
- `host_tensor_taint`: the spec's array parameter names are tainted; aliases
  (including tuple unpacking, `.data`, `.T`, `.mT`, `.real`, `.imag`) are
  tainted too. A `BinOp`, `UnaryOp`, `AugAssign`, `Compare`, `Subscript` (read
  or write), or a non-safe tensor attribute on a tainted name in host code is a
  violation. Python int arithmetic on scalars (`N`, `M`, `BLOCK`, ...) stays
  allowed. Safe tensor attributes are `shape`, `device`, `dtype`, `ndim`,
  `layout`, `is_cuda`, `requires_grad`, `grad_fn`, `names`; a detached method
  such as `f = C.copy_` is rejected by the attribute check.

Finding 6 in the same pass: `TRITON_ALLOW_CALLS` now allows `torch.device`,
`torch.finfo`, `torch.iinfo`, `torch.numel`, `.new_empty()`/`.new_zeros()` and
the six `torch.cuda` query/synchronize calls, and no longer allows
`torch.from_numpy` or the broad `torch.cuda.*`. The generic and all 12
per-problem requirements list this exact set.

### Finding 2/3 — documented limits, not sandbox fixes

The harness docstring and this section record the binding threat model: a
correct solution can cache the output tensor identity so repeated benchmark
calls become no-ops, and a kernel can modify an input because input contents are
not compared. Both work the same way in the CUDA track (a static pointer cache
in `solve`; writing to an input). This is a local learning app, not a sandbox.

The memory card now says exactly that: `not_checked` includes “the contents of
input buffers (a kernel that modifies an input is not detected)” and “writes
just outside an input buffer (its guard zone is not checked)”. The allocator
overrun and data-race lines are unchanged.

`perf_cache_031.py` is now a Compile Error because its `output is _last_out`
Compare is on a tainted tensor; the general identity-cache trick (e.g. using
`id(output)`) remains a documented limit. `input_poison_043.py` remains
Accepted, as decided.

### Finding 4 — test.case validation

`cache._valid_case_file(d, h, problem)` now parses every line:

- scalars: name, exact dtype token, numeric value against `h["scalars"]`, and no
  duplicate scalar lines;
- arrays: name, role, dtype token, element count from `nbytes`, plus the exact
  file names implied by the role and header (`values.bin - -`,
  `- output_exp.bin output_got.bin`,
  `out_in.bin out_exp.bin out_got.bin`), and no duplicate array lines;
- the set of scalar/array lines must equal the header's sets.

A mismatch raises `ExportError`, so `ensure_manifest` re-exports. The manifest
`max_bytes` is now checked as well. Cached `.bin` contents are not hashed on
every hit (cost); the cache docstring and this section document that a same-size
corruption of a cached `.bin` is not detected. Added a unit test for the scalar
edit and the got=expected edit; both return `cached=False` and restore the
original descriptor.

### Finding 5 — language switch re-renders the current tab; copies carry a language

`switchLanguage` now calls `A.setTab(A.tab)` after changing `A.lang`, so an open
Editorial or Solutions panel is rebuilt for the new language. `codeCard` and the
submission “Load into editor” call the new `A.copyCode(code, ed.language)`:
it saves the current draft, refuses an unavailable language, and switches before
copying. The reviewer repros now show the Triton notes immediately, only
`solution.py` in the Triton Solutions panel, and no CUDA code in `triton.py`.

### Finding 6 — pure torch constructors/queries

`torch.device`, `torch.finfo`, `torch.iinfo`, `torch.numel`, `Tensor.new_empty`
and `Tensor.new_zeros` are allowed; `torch.from_numpy` and broad
`torch.cuda.*` are not. `correct_torch_device_031.py` is Accepted.

### Finding 7 — client progress, picker ✔, list best/filter

- A failed resubmission keeps a language that was already solved as solved
  (the server already did; the client now does too). The top-level status is the
  union and stays solved.
- The picker’s mapped language object (`A.langs`) is updated together with the
  raw payload, so the ✔ appears on the first Accepted submit without a reload.
- The list Best column picks the minimum `best_by_language` and labels the
  language (`CUDA`/`Triton`); a legacy row with only top-level `best_ms` is
  labelled “CUDA” and titled “Best time is CUDA-only for this legacy row”.
- With a language filter, the Status filter uses
  `_summary.language_progress[lang]` (new API field), so “Triton + Solved” only
  keeps Triton solves. The old payload falls back to `solved_languages`.
- Browser repros: `browser_progress_downgrade.py` now keeps `solved`, and
  `browser_first_solve_badge.py` now shows the Triton ✔.

### Finding 8 — trusted canary for the Triton cache

`harness_arena_triton.py` compiles and launches a tiny trusted
`@triton.jit` canary before loading user code. Only a canary exception with
`device kernel image is invalid` emits `cache_error`; the user-code exceptions
in the warm-up and test loops are ordinary runtime errors and never delete the
shared cache or rerun. `cache_error_user_exc.py` now leaves the tcache marker in
place.

### Finding 9 — missing reference timing

For both languages, a ranked problem with no reference timing now stays
Accepted with `tier=None` and a warning “reference timing unavailable, tier not
computed”; solved status is recorded. The missing *user* benchmark still returns
Runtime Error. `verify_problem` still requires a gold tier for the reference
solution. `cuda_ranked_ref_none.py` is Accepted.

### Finding 10 — text/requirements accuracy

- 010 starter: the largest test is 4096 x 6144 = 25,165,824 elements, not
  > 2^31; the 64-bit offset comment is retained for safety.
- 031 starter: the largest test is 40,000,000, not 50,000,000.
- `torch.from_numpy` removed from the generic and per-problem requirements; the
  exact allowed constructors/queries/methods and the taint/dunder/cuda rules are
  listed.
- 047/048 requirements now match the enforced rules.

### Finding 11 — cache/perf-key concurrency

- `cache.export_key` takes the actual `max_bytes` (default
  `EXPORT_MAX_TEST_BYTES`) and hashes it; `_validate_manifest` checks the
  manifest’s `max_bytes`.
- `cache._prune` keeps any key whose `manifest.json` (or directory) was touched
  in the last 10 minutes, skips locked/leased keys, and tolerates vanished
  directories/locks; `languages._prune` has the same recent-key guard and
  try/except around stat/rmtree/unlink.
- `languages.triton_perf_stamp` now also hashes `languages.py` and
  `runner.py`.

### Reviewer repro table (old -> new)

| repro | old | new |
|---|---|---|
| `topk_method_047.py` | Accepted 10/10, gold | Compile Error: `.topk()` not allowed |
| `dunder_matmul_view_048.py` | Accepted 14/14, gold | Compile Error: `.view()` not allowed |
| `dunder_matmul_048.py` | Accepted, host matmul | Compile Error: `.__matmul__` not allowed |
| `dunder_add_001.py` | Accepted | Compile Error: `.__add__` not allowed |
| `torch_cuda_comm_001.py` | Accepted | Compile Error: `torch.cuda.comm.reduce_add` not allowed |
| `host_only_001.py` | Accepted | Compile Error: tainted alias arithmetic |
| `correct_torch_device_031.py` | Compile Error | Accepted |
| `perf_cache_031.py` | Accepted, no-op gold | Compile Error (tainted Compare); general trick documented |
| `input_poison_043.py` | Accepted, gold | Accepted (documented limit; memory card corrected) |
| `cache_case_tamper.py` | cache hit, edited N passed | `cached=False`, edited N fails |
| `cache_case_samefile.py` | cache hit, got=exp passed | `cached=False`; the old script then has no C++ checks |
| `cache_error_user_exc.py` | tcache deleted/re-ran | Runtime Error; tcache marker present |
| `cuda_ranked_ref_none.py` | Runtime Error | Accepted, tier None, warning |
| `custom_run.py` | Passed | Passed (custom UI-shaped run) |
| `browser_stale_editorial.py` | no Triton notes after switch | Triton notes present |
| `browser_stale_panel.py` | stale CUDA cards | only `solution.py` |
| `browser_language_leak.py` | CUDA written to `triton.py` | no leak (`triton.py` unchanged) |
| `browser_progress_downgrade.py` | solved -> attempted | solved preserved |
| `browser_first_solve_badge.py` | no ✔ | Triton ✔ after Accept |

### Checks (exit codes)

- `python3 -m unittest discover -s tests` -> 120 tests OK, exit 0.
- `python3 pz.py arena verify --lang triton 1 10 31 40 42 43 47 48 51 58 59 65`
  twice -> 12 OK both, identical tiers (031 slow, 040/058/059/065 silver,
  042/043/047/048/051 slow; 001/010 unranked).
- `python3 pz.py arena verify --lang triton` -> `Summary: OK 12  BAD 0  SKIP 3
  MISSING 85`, exit 0.
- `python3 $S/compare_cuda.py` -> 100 checked, 0 mismatches, exit 0.
- `python3 pz.py arena verify --lang cuda` (full 120) -> `Summary: OK 120  BAD 0  SKIP 0  MISSING 0`, exit 0.
- `python3 pz.py verify` -> 23 OK, exit 0; `python3 pz.py verify --track triton`
  -> 16 OK, exit 0.
- `python3 tests/browser_arena.py --port 8150 --cdp-port 9360 --shots $S/shots_r2`
  -> 109 checks, 0 failed, exit 0.
- `python3 tests/browser_lessons.py --port 8151 --cdp-port 9361 --shots
  $S/shots_r2_lessons --skip-runs` -> 14184 checks, 0 failed, exit 0.
- 24 A1.3 wrong variants -> 24/24 non-Accepted.
- `custom_run.py` on 051 and 059 -> Passed, exit 0; `dunder_matmul_048.py` ->
  Compile Error (host `.__matmul__`).
- Own server/Chrome stopped; no listener on 8150/8151/9360/9361. The owner’s
  server was not touched.

## A1 review round 2 taint follow-up (2026-11-13)

Status: complete. The name-based `host_tensor_taint` was replaced by an
expression-level, fixed-point taint analysis. All six reported leaks and every
extra variant are now Compile Error; pilots, puzzle rules and the must-stay
patterns are unchanged.

### Design

`checker/triton_rules.py:_rule_host_tensor_taint` still uses the existing
arena-only rule kind (so the rule config in `arena_engine/languages.py` is
unchanged) but now works on expressions:

- A **tensor expression** is any expression containing a tainted `Name`, except
  inside a safe metadata/scalar query: `X.shape`, `X.shape[i]`, `X.ndim`,
  `X.dtype`, `X.device`, `X.size(...)`, `X.stride(...)`, `X.numel()`, `X.dim()`,
  `X.element_size()`, `X.is_contiguous()`, `X.data_ptr()`. The query result is
  untainted, and query chaining (`X.shape[0]`, `X.device.index`,
  `X.dtype.itemsize`) stays untainted.
- **Taint sources.** Names are tainted when bound from a tensor expression by
  `Assign`/`AnnAssign`/`NamedExpr` targets, `AugAssign`, `For` and
  comprehension targets, `with ... as`, positional and keyword-only
  function/lambda defaults, and the parameters of any host function or lambda
  defined in the file when a call site passes a tensor expression positionally,
  by keyword, through `*args` or through `**kwargs`. A host function object used
  other than as a direct call or as a kernel-launch grid (`k[grid]`) taints all
  of its parameters conservatively. Assignment destructuring handles tuples,
  lists and starred targets; assignment into a subscript/attribute taints the
  base container, not the index variable. The analysis iterates to a fixed
  point and taint is file-wide by name (closures see the same names).
- **Violations in host code (non-`@triton.jit`).** `BinOp`, `UnaryOp`
  (including `not`), `BoolOp`, `Compare`, `Subscript` (load or store),
  `AugAssign`, `For`/comprehension iterating a tensor expression, and a `Call`
  with a tensor-expression argument (including `*`/`**` arguments). The existing
  attribute check stays (safe metadata attributes and the pure-query methods are
  the only attributes allowed on a tensor expression).
- **Call allowlist.** A tensor argument is allowed only for:
  - a kernel launch `k[grid](...)` where the subscripted base is an in-file
    `@triton.jit` name;
  - a direct call to a host function/lambda defined in the file (its parameters
    are tainted instead, so arithmetic inside is still caught);
  - the pure constructors/queries `torch.empty`, `torch.zeros`, `torch.ones`,
    `torch.full`, `torch.empty_like`, `torch.zeros_like`, `torch.ones_like`,
    `torch.full_like`, `torch.arange`, `torch.tensor`, `torch.device`,
    `torch.finfo`, `torch.iinfo`, `torch.numel`, and `len`, `isinstance`;
  - `Tensor.new_empty(...)` and `Tensor.new_zeros(...)`.

  Everything else with a tensor argument is a violation: `sum`, `map`, `zip`,
  `list`, `tuple`, `iter`, `next`, `sorted`, `min`, `max`, `abs`, `pow`, `int`,
  `float`, `str`, `triton.cdiv`, `triton.next_power_of_2`, ... .

Messages are one-liners prefixed with the line number. The old
`_tainted_operand`/`_taint_source` helpers were removed; `_binding_names` is the
new target binder. `host_tensor_math` and all puzzle rule sets are untouched.

The generic requirements text (`arena_api.TRITON_GENERIC_REQUIREMENTS`) and the
12 pilot `triton/requirements.md` now state the added bans (iterating over a
tensor, putting one in a container and using it, and passing one to builtins).

### Repros (old -> new)

| Repro | Old | New |
|---|---|---|
| `$S/mine/r2k/cont.py` | Accepted (container) | Compile Error: `line 11: Python may not index a problem tensor or a container holding one.` |
| `$S/mine/r2k/defarg.py` | Accepted (default args) | Compile Error: same container/index message, line 11 |
| `$S/mine/r2k/helper2.py` | Accepted (untainted helper params) | Compile Error: same container/index message, line 9 |
| `$S/mine/r2b/sumcopy.py` | Accepted (`sum((A, B))`) | Compile Error: `line 11: Python may not pass a problem tensor to 'sum'` |
| `$S/mine/r2b/tsum.py` | Accepted (`sum(t)`) | Compile Error: `line 12: Python may not pass a problem tensor to 'sum'` |
| `$S/mine/r2b/mapsum.py` | Accepted (`list(map(sum, zip(...)))`) | Compile Error: `line 11: Python may not index a problem tensor or a container holding one.` |
| `$S/mine/r2k/foralias.py` | Accepted (loop target) | Compile Error: `line 10: Python may not iterate over a problem tensor.` |
| `$S/mine/r2k/loop.py` | Accepted (loop target) | Compile Error: line 10, iterate |
| `$S/mine/r2k/lst.py` | Accepted (list) | Compile Error: line 11, container/index |
| `$S/mine/r2k/walrus.py` | Accepted (walrus) | Compile Error: line 10, compare |
| `$S/mine/r2k/helper.py` | Accepted (`copy_` on helper params) | Compile Error: line 9, `.copy_()` not allowed |
| `$S/mine/r2k/lam.py` | Accepted (`set_` on a default arg) | Compile Error: line 11, `.set_()` not allowed |
| `$S/mine/r2b/cdivA.py` | Accepted (`triton.cdiv(A, 1)`) | Compile Error: line 11, tensor passed to `triton.cdiv` |
| `$S/rev2/topk_method_047.py` | Compile Error | Compile Error (`.topk()`) |
| `$S/rev2/dunder_matmul_view_048.py` | Compile Error | Compile Error (`.view()`) |
| `$S/rev2/dunder_matmul_048.py` | Compile Error | Compile Error (`.__matmul__()`) |
| `$S/rev2/dunder_add_001.py` | Compile Error | Compile Error (`.__add__()`) |
| `$S/rev2/torch_cuda_comm_001.py` | Compile Error | Compile Error (`torch.cuda.comm`) |
| `$S/rev2/host_only_001.py` | Compile Error | Compile Error (alias arithmetic) |
| `$S/rev2/perf_cache_031.py` | Compile Error | Compile Error (tainted Compare) |
| `$S/rev2/correct_torch_device_031.py` | Accepted | Accepted |

Must-stay checks (unit-tested and present in the pilots): the grid lambda
`lambda meta: (triton.cdiv(N, meta["BLOCK"]),)`, `args = (A, B, C, N)` plus
`k[grid](*args)`, `M, K = A.shape`, `n = A.numel()`, int arithmetic on `N`/`M`/
`BLOCK`/shape values, `out = torch.empty_like(A)` passed to a kernel, metadata
allocations (`torch.empty(A.shape, device=A.device)`), and host helpers that only
launch kernels.

### Checks (exit codes)

- `python3 -m unittest discover -s tests` -> 123 tests OK, exit 0.
- `python3 pz.py arena verify --lang triton 1 10 31 40 42 43 47 48 51 58 59 65`
  -> 12 OK (solutions + naives), exit 0.
- `python3 pz.py arena verify --lang triton` -> `Summary: OK 12  BAD 0  SKIP 3
  MISSING 85`, exit 0.
- `python3 pz.py verify --track triton` -> 16 OK, exit 0; `python3 pz.py verify`
  -> 23 OK, exit 0 (puzzle rule sets unchanged).
- 24 A1.3 wrong variants -> 24/24 non-Accepted.
- The six reported files, the seven extra r2k/r2b variants and the rev2
  finding-1 cheats -> every one Compile Error; `correct_torch_device_031.py` ->
  Accepted.
- No server or Chrome was started for this follow-up; the owner's server
  (pid 2422273) was not touched.

## A1 taint follow-up 2 (2026-11-13)

Status: complete. A call to an in-file host function/lambda is now itself a
tensor expression when a `return`, `yield` or `yield from` value (or a lambda
body) is a tensor expression. This is computed in the same fixed point, so a
returned call chain is followed; `h = fa` aliases carry the same result taint.
`global`/`nonlocal` names were already file-wide and are now covered by a test.
Scalar/metadata returns, including
`def _grid(n): return (triton.cdiv(n, 1024),)` used as `k[_grid(N)](...)`, and
helpers returning `x.numel()`, `x.shape` or `n * 2 + 1`, stay untainted.

| Repro | Before | After |
|---|---|---|
| `$S/mine/r2c/ret.py` | Accepted | Compile Error: line 15, tensor passed to `sum` |
| `$S/mine/r2c/gen.py` | Accepted | Compile Error: line 14, tensor passed to `sum` |
| `$S/mine/r2c/lamret.py` | Compile Error | Compile Error (unchanged) |
| `$S/mine/r2c/cls.py` | Compile Error | Compile Error (unchanged) |
| all `$S/mine/r2k`, `r2b` files | Compile Error | Compile Error (unchanged) |

Checks: `python3 -m unittest discover -s tests` -> 125 tests OK, exit 0;
`pz.py arena verify --lang triton 1 10 31 40 42 43 47 48 51 58 59 65` -> 12 OK,
exit 0; `pz.py arena verify --lang triton` -> `OK 12 BAD 0 SKIP 3 MISSING 85`,
exit 0; `pz.py verify --track triton` -> 16 OK, exit 0; 24 A1.3 wrong variants
-> 24/24 non-Accepted; `correct_torch_device_031.py` -> Accepted. No server or
Chrome was started.


## Editor: autocomplete and live lint (2026-11-14)

Built in the shared CodeMirror adapter (`web/editor.js`) and a new lint backend:

- **Autocomplete** (`show-hint`): merges words already in the document, a generated dictionary
  (`web/hints_data.js`, from `checker/gen_hints.py` run with the Triton venv), and page context names
  (puzzle `#define`s / Triton test constants, arena `solve()` parameters). Prefix matches rank before
  case-insensitive substrings; at most 30 items; each item shows the name plus a dimmed signature/first
  docstring line. It opens after two word characters and after `.`/`::`, Ctrl-Space opens it manually,
  Tab/Enter accept only while it is open, Esc closes it. Closebrackets and Ctrl-/ (Cmd-/) comment
  toggling are enabled. The popup is themed in light/dark and fits 360 px.
- **Hint data**: 362 Triton entries (153 public `triton.language` names from installed triton 3.9.0 with
  signatures/docstrings, `triton.jit/cdiv/next_power_of_2/Config/autotune`, 29 torch/Tensor
  allocation/query names, Python keywords/builtins) and 215 CUDA entries (C++ keywords/types, CUDA
  qualifiers, built-ins, warp/atomic/math intrinsics, runtime API, vector types and WMMA). Context names:
  11 constants from 9 CUDA puzzle `test.cu` files and 11 constants from 7 Triton puzzle `test.py` files.
- **Live lint** (`POST /api/lint`, `checker/live_lint.py`): returns diagnostics in the user's line
  numbers. Triton does a `compile()` syntax check, reuses the judge's puzzle/arena AST rules from
  `checker/triton_rules.py`, and adds a `symtable`/builtins undefined-name warning. CUDA reuses the
  puzzle regex rules / `arena_engine.languages.cuda_rules` on every pause and runs an `nvcc -ptx`
  compile-only check (same flags/includes as the judge, no link, no GPU) after the client's 1 s
  additional idle. Results are cached by code+context under `build/live-lint/` (64-entry pruning), one
  nvcc job at a time (a newer request supersedes a queued older one), 20 s cap. While
  `runner.GPU_LOCK` is held the nvcc part is skipped with `compile_skipped: "busy"`; the CodeMirror
  lint addon shows squiggles, its own gutter, tooltips and a status line ("checking…", "N problems",
  “compile check skipped while a run is in progress”). The **Compile check** toggle turns nvcc checks
  off but leaves static checks on; stale responses are discarded.

Typical latency: Triton lint median 3.5 ms (p95 3.6 ms); a cache-miss nvcc check ~340 ms, a cache hit
~1 ms.

False-positive sweep: all 23 CUDA puzzle solutions, all 16 Triton puzzle solutions, all 120 arena
`cuda/solution.cu` and all 12 arena `triton/solution.py` (171 files) produced **zero error
diagnostics**. One nvcc warning remains in arena `e2e-vector-add` (“variable `err` was set but never
used”), classified as a warning, not an error.

Checks: `python3 -m unittest discover -s tests` -> 137 tests OK, exit 0 (includes the lint API and the
sweep); `tests/browser_editor.py` -> 22 checks, 0 failed, exit 0; `tests/browser_arena.py` -> 109
checks, 0 failed; `tests/browser_lessons.py --skip-runs` -> 14184 checks, 0 failed;
`pz.py verify --track triton 1` and `pz.py verify 1` -> exit 0 each. Screenshots in
`$S/shots_editor/` (`editor_hints_{1280,360}_{dark,light}.png`,
`editor_lint_{1280,360}_{dark,light}.png`, plus focused popup/marker shots). No server or Chrome was
left running.


## Phase A2 batch 1 (2026-11-14)

Step 0 + the first 24 arena problems now have Triton implementations. The full Triton track is
36 OK / 3 SKIP / 61 MISSING.

### Shared requirements text

`arena_api._requirements` now returns the problem's own `triton/requirements.md` bullets followed by
one generated generic block. The 12 pilot files were stripped to problem-specific bullets; every
batch-1 file contains only its own bullets. The generic text is:

- Write `solve(...)` in Python. It receives the problem's arrays as torch CUDA tensors and its sizes
  and scalars as Python numbers.
- All the computing happens in `@triton.jit` kernels that you launch. Python only sets things up: it
  may read shapes and strides, allocate scratch buffers and launch kernels.
- Python may not compute with the problem's tensors in any way: no torch math, no arithmetic,
  comparisons or indexing on them, and no passing them to `sum`, `max` or other functions. Integer
  maths on sizes is fine.
- Import only `triton`, `torch` and `math`.

followed by a collapsed `:::details Exactly what Python may call` block whose tensor-method, torch-call,
`torch.cuda` and `torch.backends.*` lists are rendered from `TRITON_TENSOR_METHODS`,
`TRITON_ALLOW_CALLS` and `TRITON_CUDA_CALLS` in `arena_engine/languages.py`, so the text cannot drift
from the enforced rules.

### Description wording

Only the five “solve receives device pointers” sentences were changed:

| File | Before | After |
|---|---|---|
| `001-vector-add` | All three arrays live in GPU memory; `solve` receives device pointers. | All three arrays live in GPU memory; `solve` receives them in GPU memory. |
| `002-saxpy` | `x`, `y` and `out` live in GPU memory; `solve` receives device pointers. | `x`, `y` and `out` live in GPU memory; `solve` receives the arrays in GPU memory. |
| `009-reverse-array` | The array lives in GPU memory and `solve` receives a device pointer. | The array lives in GPU memory and `solve` receives it there. |
| `010-matrix-addition` | All three matrices live in GPU memory; `solve` receives device pointers. | All three matrices live in GPU memory; `solve` receives the arrays in GPU memory. |
| `013-rgb-to-grayscale` | All arrays live in GPU memory; `solve` receives device pointers. | All arrays live in GPU memory; `solve` receives them in GPU memory. |

Alignment bullets (“All device pointers are at least 16-byte aligned…”) were left alone; they are not
the “solve receives” phrase family.

### Batch 1 results

| id | slug | status | perf | sol tier r1/r2 | naive tier r1/r2 | ratio r1/r2 | note |
|---|---|---|---|---|---|---|---|
| 002 | saxpy | full | false | –/– | –/– | –/– | elementwise |
| 003 | relu | full | false | –/– | –/– | –/– | exact max |
| 004 | leaky-relu | full | false | –/– | –/– | –/– | strict `x > 0` |
| 005 | sigmoid | full | false | –/– | –/– | –/– | stable sigmoid |
| 006 | gelu | full | false | –/– | –/– | –/– | tanh form |
| 007 | silu | full | false | –/– | –/– | –/– | stable sigmoid |
| 008 | value-clipping | full | false | –/– | –/– | –/– | exact clamp |
| 009 | reverse-array | full | true | gold/gold | bronze/bronze | 2.13/2.14 | in-place swap; naive out-of-place |
| 011 | matrix-copy | full | false | –/– | –/– | –/– | 2D copy |
| 012 | matrix-transpose | adapted | false | –/– | –/– | –/– | learner note; no shared-tile control |
| 013 | rgb-to-grayscale | full | false | –/– | –/– | –/– | 3-pixel strided gather |
| 014 | color-inversion | full | true | gold/gold | slow/slow | 2.67/2.66 | pixel load/store; naive byte-wise tiny blocks |
| 015 | interleave | full | false | –/– | –/– | –/– | two strided stores |
| 016 | image-flip | full | true | gold/gold | bronze/bronze | 2.04/2.02 | per-pixel C bytes; naive per byte |
| 017 | swiglu | full | false | –/– | –/– | –/– | two halves, stable silu |
| 018 | geglu | full | false | –/– | –/– | –/– | two halves, tanh GELU |
| 019 | rainbow-table | full | true | gold/gold | very slow/very slow | 18.76/19.34 | register hash chain; naive one launch per round |
| 020 | one-hot | full | false | –/– | –/– | –/– | write-bound; see triage change |
| 021 | gather | full | false | –/– | –/– | –/– | arbitrary index |
| 022 | outer-product | full | true | gold/gold | silver/silver | 1.47/1.46 | 2D tile; naive tiny flat blocks |
| 023 | polynomial-eval | full | true | gold/gold | very slow/very slow | 9.98/9.75 | Horner; naive libdevice `pow` |
| 024 | mandelbrot | full | false | –/– | –/– | –/– | block loop with `max_iter` bound |
| 025 | threshold | full | true | gold/gold | silver/silver | 1.45/1.44 | byte map; naive tiny blocks |
| 026 | count-equal | full | true | gold/gold | slow/slow | 2.68/2.69 | block sum + one atomic |

Ratios are naive/reference (`solution.py`) from the two full verification runs. Every perf-true naive
is a lower tier on both runs and at least 0.13 away from any tier limit (022 at 1.46–1.47, silver).

### Triage changes

- `012-matrix-transpose`: `triage.json` says `none` (the CUDA lesson is the explicit padded shared
  tile), but the problem meta was already `adapted`, the batch expects 24 new OKs, and a functional
  transpose is possible in Triton. It stays `adapted` with a learner note saying the shared-memory
  tile and +1 padding are chosen by the compiler instead.
- `020-one-hot`: triage asked for perf, but the row-serial and tiny-block honest naives measured only
  7–10% slower than the reference and both stayed **gold**; one-hot is pure write bandwidth. Triton
  `perf` is set to `false` for this language and the reason is recorded here.

### Checks

- `python3 -m unittest discover -s tests` -> 138 tests OK, exit 0.
- `python3 pz.py arena verify --lang triton <batch + pilots>` (twice) -> 36 OK / 0 BAD both runs,
  exit 0; tiers and ratios stable as above.
- `python3 pz.py arena verify --lang triton` -> `OK 36  BAD 0  SKIP 3  MISSING 61`, exit 0.
- `python3 $S/compare_cuda.py` -> 100 checked, 0 mismatches, exit 0.
- `python3 pz.py arena verify --lang cuda 2 9 12 19 26` -> 5 OK, exit 0.
- `python3 tests/browser_arena.py --port 8150 --cdp-port 9360 --shots $S/shots_b1` -> 129 checks,
  0 failed, exit 0; screenshots of saxpy Triton requirements in
  `$S/shots_b1/arena_saxpy_triton_{1280,360}_{dark,light}.png`.


## Phase A2 batch 2 (2026-11-14)

The reduction/norm batch is complete. The Triton track is now **52 OK / 0 BAD / 3 SKIP / 45
MISSING**.

### Batch 2 results

| id | slug | status | perf | sol r1/r2 | naive r1/r2 | ratio r1/r2 | note |
|---|---|---|---|---|---|---|---|
| 027 | matrix-vector | full | true | gold/gold | very slow/very slow | 13.76/13.57 | row dot product; naive scalar row |
| 028 | conv1d-valid | adapted | true | gold/gold | very slow/very slow | 99.90/100.89 | learner note; naive one output per program |
| 029 | linear-relu | adapted | true | gold/gold | very slow/very slow | 26.06/26.06 | learner note; naive serial per-output dot |
| 030 | pairwise-distance-aos | full | false | –/– | –/– | –/– | flat strided AoS reads |
| 032 | dot-product | full | true | gold/gold | bronze/bronze | 1.84/1.83 | fused reduction; naive materialises products |
| 033 | argmax | full | true | gold/gold | very slow/very slow | 40.05/40.24 | left tie-break; naive one CTA |
| 034 | row-argmax | full | true | gold/gold | very slow/very slow | 13.51/13.55 | row tile; naive scalar row |
| 035 | softmax | full | true | gold/gold | slow/slow | 4.24/4.29 | stable global max/sum; naive one CTA, three passes |
| 036 | log-softmax-rows | full | true | gold/gold | very slow/very slow | 14.52/14.25 | stable per-row LSE; naive scalar row |
| 037 | layer-norm | full | true | gold/gold | very slow/very slow | 19.72/19.84 | two-pass mean/variance; naive scalar row |
| 038 | rms-norm | full | true | gold/gold | very slow/very slow | 12.99/12.83 | row sum of squares; naive scalar row |
| 039 | batch-norm | full | true | gold/gold | very slow/very slow | 126.48/124.06 | column partials; naive one column per program |
| 041 | prefix-sum | full | true | gold/gold | very slow/very slow | 14.75/14.82 | block scans + offsets; naive re-sums block totals |
| 044 | mean-squared-error | full | true | gold/gold | bronze/bronze | 1.75/1.76 | fused reduction; naive materialises squares |
| 045 | cross-entropy | full | true | gold/gold | very slow/very slow | 8.17/8.22 | stable row LSE; naive scalar row |
| 046 | kl-divergence | full | true | gold/gold | very slow/very slow | 14.69/14.83 | `P==0` guard; naive scalar row |

Ratios are naive/reference from the two verification runs. Every perf-true naive is a lower tier on
both runs and at least **0.15** from every tier boundary (044 at 1.75–1.76, bronze).

### Triage changes

No status or perf intent changed. `028` and `029` were already `adapted` and got the required learner
notes. A few triage-suggested naive formulations are numerically wrong or cannot pass the tests, so the
naive uses a correct slower form instead:

- `033`: a packed key with per-element `atomic_max` was replaced by the correct-but-slow one-CTA scan.
- `035`: “exp without subtracting the max” overflows on the ±1000 tests; the naive is a stable
  one-CTA three-pass softmax.
- `036`/`037`: the triage one-pass/underflow variants fail the large-value or cancellation tests; the
  naives use correct scalar per-row passes.
- `041`: the fully sequential scan failed the scaled prefix-sum tolerance on the 1M cancellation test;
  the naive does block scans and then re-sums all previous block totals per block.

### Tests

`tests/test_arena_verify.py` now has `BATCH2` alongside `BATCH1` (52 verified, 45 missing); the
“full but still MISSING” and `--strict` examples use `073-moe-topk-gating` instead of softmax.
`tests/test_live_lint.py` expects 52 arena Triton solutions, and `tests/browser_arena.py` uses
`moe-topk-gating` for the coming-soon language case.

### Checks

- `python3 -m unittest discover -s tests` -> 138 tests OK, exit 0.
- `python3 pz.py arena verify --lang triton <batch-2 ids>` (twice) -> 16 OK / 0 BAD both runs,
  exit 0; tiers and ratios above.
- `python3 pz.py arena verify --lang triton` -> `OK 52  BAD 0  SKIP 3  MISSING 45`, exit 0.
- `python3 $S/compare_cuda.py` -> 100 checked, 0 mismatches, exit 0.
- `python3 tests/browser_arena.py --port 8150 --cdp-port 9360 --shots $S/shots_b2` -> 129 checks,
  0 failed, exit 0.
- No own server or Chrome left running.


## Phase A2 batch 3 (2026-11-14)

The matmul/conv/stencil batch is complete. The Triton track is now **72 OK / 0 BAD / 3 SKIP / 25
MISSING**.

### Batch 3 results

| id | slug | status | perf | sol r1/r2 | naive r1/r2 | ratio r1/r2 | note |
|---|---|---|---|---|---|---|---|
| 049 | batched-matmul | adapted | true | gold/gold | very slow/very slow | 6.24/6.25 | tl.dot, batch on grid.z |
| 050 | matmul-fp16 | adapted | true | gold/gold | very slow/very slow | 29.88/29.44 | fp16 tl.dot, fp32 accumulator |
| 052 | conv2d | adapted | true | gold/gold | very slow/very slow | 5.36/5.36 | flat output tile, tap loop |
| 053 | gaussian-blur | adapted | true | gold/gold | slow/slow | 4.22/4.20 | two separable passes |
| 054 | max-pool-2d | adapted | true | gold/gold | very slow/very slow | 67.19/67.21 | masked KxK windows |
| 055 | jacobi-2d | adapted | true | gold/gold | very slow/very slow | 25.99/25.64 | one launch per iteration |
| 056 | integral-image | full | true | gold/gold | very slow/very slow | 7.73/7.84 | scalar row then column scans |
| 057 | rope | full | true | gold/gold | very slow/very slow | 32.00/31.62 | cos/sin once per token |
| 060 | range-sum-queries | full | true | gold/gold | very slow/very slow | 6.91/6.87 | two-level scalar block prefix |
| 061 | n-body-forces | adapted | true | gold/gold | very slow/very slow | 24.60/24.53 | broadcast (BLOCK_I, BLOCK_J) tile |
| 062 | nearest-neighbor | adapted | true | gold/gold | bronze/bronze | 1.96/1.97 | per-query 32-point vector chunks |
| 063 | merge-sorted | adapted | true | gold/gold | slow/slow | 2.66/2.64 | coarse 16K-output merge chunk |
| 064 | adamw-step | full | false | –/– | –/– | –/– | uniform pow is hoisted; naive not slower |
| 066 | dequantize-int4 | full | false | –/– | –/– | –/– | output-bandwidth bound; per-element same |
| 067 | nchw-to-nhwc | adapted | false | –/– | –/– | –/– | functional transpose |
| 068 | hadamard-transform | adapted | true | gold/gold | very slow/very slow | 6.24/6.20 | per-row scalar butterfly stages |
| 069 | linear-recurrence | full | true | gold/gold | bronze/bronze | 1.94/1.96 | block scan + per-block carry re-sum |
| 070 | causal-depthwise-conv1d | adapted | false | –/– | –/– | –/– | per-element naive not measurably slower |
| 071 | group-norm | full | true | gold/gold | silver/silver | 1.48/1.48 | small 32-element group blocks |
| 072 | fused-residual-rmsnorm | full | false | –/– | –/– | –/– | unfused naive only 1.20x, too close to gold |

Every perf-true naive is a lower tier on both runs and at least **0.12** from any tier boundary (071 at
1.48, silver).

Follow-up restored the eight tiers that had been dropped for “too slow” naives: 052 flat output tile,
056 scalar row/column scans, 060 two-level scalar block prefix, 062 per-query 32-point vector chunks,
063 coarse 16K-output merge chunks, 068 per-row scalar butterfly stages, 069 block scan plus a
per-block carry re-sum, and 071 small 32-element group blocks. All eight pass every test and land in a
strictly lower tier on both runs with at least 0.12 margin.

### Triage changes

- `067-nchw-to-nhwc`: triage `none` → **adapted**. A functional Triton layout transpose is possible; the
  CUDA shared-memory corner-turn/bank-conflict lesson is not. Learner note added.
- Perf stays false only where an honest naive genuinely cannot be slower: `064` (Triton hoists the
  uniform bias-correction pow), `066` (output-bandwidth bound), `070` (per-element naive is not
  measurably slower), `072` (unfused two-kernel naive is only 1.20x, too close to gold).

Also fixed a generic Triton fp16 selftest issue: `arena_engine/languages.py` now writes half-precision
expected bins with `struct.pack("<e")`, because `array.array("e")` is not portable.

### Tests

`tests/test_arena_verify.py` now has `BATCH3` alongside `BATCH1`/`BATCH2` (72 verified, 25 missing);
`tests/test_live_lint.py` expects 72 arena Triton solutions. The `073-moe-topk-gating` missing example
stays valid.

### Checks

- `python3 -m unittest discover -s tests` -> 138 tests OK, exit 0.
- `python3 pz.py arena verify --lang triton <batch-3 ids>` (twice) -> 20 OK / 0 BAD both runs,
  exit 0; tiers and ratios above.
- `python3 pz.py arena verify --lang triton` -> `OK 72  BAD 0  SKIP 3  MISSING 25`, exit 0.
- `python3 $S/compare_cuda.py` -> 100 checked, 0 mismatches, exit 0.
- `python3 tests/browser_arena.py --port 8150 --cdp-port 9360 --shots $S/shots_b3` -> 129 checks,
  0 failed, exit 0.
- No own server or Chrome left running.


## Phase A2 batch 4 (2026-11-14)

The attention/sort/FFT/graph batch is complete. The Triton track is now **90 OK / 0 BAD / 3 SKIP / 7
MISSING**.

### Batch 4 results

| id | slug | status | perf | sol r1/r2 | naive r1/r2 | ratio r1/r2 | note |
|---|---|---|---|---|---|---|---|
| 073 | moe-topk-gating | full | true | gold/gold | bronze/bronze | 2.38/2.37 | packed top-k 8, stable weights |
| 074 | sliding-window-max | adapted | true | gold/gold | bronze/bronze | 2.32/2.31 | sparse-table doubling, log2(W) passes |
| 075 | prime-sieve | full | true | gold/gold | slow/slow | 3.19/3.16 | vector marking per base value |
| 076 | softmax-attention | full | true | gold/gold | slow/slow | 2.96/2.89 | online softmax, 32-query tiles |
| 077 | causal-attention | full | true | gold/gold | bronze/bronze | 1.70/1.72 | masked online softmax |
| 078 | multi-head-attention | full | true | gold/gold | slow/slow | 2.98/2.98 | lengths mask, packed heads |
| 079 | flash-attention | full | true | gold/gold | slow/slow | 3.09/3.11 | online softmax + natural-log lse |
| 080 | grouped-query-attention | full | true | gold/gold | slow/slow | 4.21/4.21 | kv-head sharing, decode-aware |
| 081 | sliding-window-attention | full | true | gold/gold | slow/slow | 2.98/2.99 | windowed key tiles |
| 082 | linear-attention | full | true | gold/gold | slow/slow | 4.12/4.18 | chunked state + prefix scan |
| 083 | paged-attention-decode | full | true | gold/gold | very slow/very slow | 38.9/39.0 | page-table gather, online softmax |
| 084 | radix-sort | adapted | true | gold/gold | slow/slow | 3.55/3.54 | four stable 8-bit LSD passes |
| 085 | sort-floats | adapted | true | gold/gold | slow/slow | 3.40/3.40 | sortable-bit radix sort |
| 086 | kmeans | full | true | gold/gold | very slow/very slow | 15.97/15.93 | exact int32 distances, int64 sums |
| 087 | fft-1d | adapted | true | gold/gold | very slow/very slow | 6.34/6.32 | radix-2 stages, exact twiddles |
| 088 | bfs | adapted | true | gold/gold | slow/slow | 2.61/2.64 | hybrid small/large frontiers |
| 089 | floyd-warshall | adapted | true | gold/gold | very slow/very slow | 37.2/37.4 | one tiled kernel per k |
| 090 | connected-components | adapted | true | gold/gold | bronze/bronze | 1.95/1.97 | CAS union-find + pointer jumping |

Every perf-true naive is a lower tier on both runs and at least **0.097** from any tier boundary
(077 at 1.70/1.72, bronze).

### Triage changes

- No status changes. `074`, `084`, `085`, `087`, `088`, `089` and `090` gained the required
  learner-facing note; all eighteen problems rank performance.

### Tests

`tests/test_arena_verify.py` now has `BATCH4` alongside `BATCH1`–`BATCH3` (90 verified, 7 missing).
The “full but still MISSING” example moved from `073-moe-topk-gating` to `094-layernorm-backward` in
`tests/test_arena_verify.py`, `tests/test_tracks_api.py` and `tests/browser_arena.py`;
`tests/test_live_lint.py` expects 90 arena Triton solutions.

### Checks

- `python3 -m unittest discover -s tests` -> 138 tests OK, exit 0.
- `python3 pz.py arena verify --lang triton <batch-4 ids>` (twice) -> 18 OK / 0 BAD both runs,
  exit 0; tiers and ratios above.
- `python3 pz.py arena verify --lang triton` -> `OK 90  BAD 0  SKIP 3  MISSING 7`, exit 0.
- `python3 $S/compare_cuda.py` -> 100 checked, 0 mismatches, exit 0.
- `python3 tests/browser_arena.py --port 8150 --cdp-port 9360 --shots $S/shots_b4` -> 0 failed,
  exit 0.
- No own server or Chrome left running.


## Phase A2 batch 5 (2026-11-14)

The hardest-problem batch is complete. The Triton track is now **97 OK / 0 BAD / 3 SKIP / 0
MISSING**.

### Batch 5 results

| id | slug | status | perf | sol r1/r2 | naive r1/r2 | ratio r1/r2 | note |
|---|---|---|---|---|---|---|---|
| 093 | fused-linear-cross-entropy | full | true | gold/gold | bronze/bronze | 2.00/1.98 | online LSE over class tiles, no N x C |
| 094 | layernorm-backward | full | true | gold/gold | very slow/very slow | 12.41/12.41 | two-pass row stats, fp64 column atomics |
| 095 | attention-backward | full | true | gold/gold | bronze/bronze | 1.78/1.77 | four-pass FlashAttention-2 backward |
| 096 | top-p-sampling | adapted | true | gold/gold | very slow/very slow | 50.3/50.4 | exact integer mass bisection |
| 097 | non-max-suppression | adapted | true | gold/gold | slow/slow | 3.02/3.02 | bitonic visit order + vectorized greedy |
| 098 | selective-scan | full | true | gold/gold | slow/slow | 3.84/3.86 | one vector state per (batch, channel) |
| 100 | transformer-block | full | true | gold/gold | bronze/bronze | 1.73/1.75 | LN/QKV/flash attention/MLP, fused epilogues |

Every perf-true naive is a lower tier on both runs and at least **0.13** from any tier boundary
(100 at 1.73/1.75, bronze; 095 at 1.78/1.77, bronze).

### Triage changes

- No status changes. `096-top-p-sampling` and `097-non-max-suppression` gained the required
  learner-facing notes; all seven problems rank performance.

### Tests

`tests/test_arena_verify.py` now has `BATCH5` alongside `BATCH1`–`BATCH4` (97 verified, 0 missing).
With no real missing problem left, the missing path is covered by a temporary `Problem` built from a
copied `meta.json` with no `triton/` directory (triage plus the `cmd_arena_verify` MISSING/`--strict`
exit codes), and `tests/test_tracks_api.py` exercises the missing `available=false` payload through a
fake Problem and `arena_api.problem_payload`. The browser test keeps the disabled `none`-problem
check on `int8-gemm` and now checks that `layernorm-backward` is enabled; the missing-specific UI
state was dropped because no real target remains. `tests/test_live_lint.py` expects 97 arena Triton
solutions.

### Checks

- `python3 -m unittest discover -s tests` -> 138 tests OK, exit 0.
- `python3 pz.py arena verify --lang triton <batch-5 ids>` (twice) -> 7 OK / 0 BAD both runs,
  exit 0; tiers and ratios above.
- `python3 pz.py arena verify --lang triton` -> `OK 97  BAD 0  SKIP 3  MISSING 0`, exit 0.
- `python3 pz.py arena verify --lang triton --strict` -> exit 0.
- `python3 $S/compare_cuda.py` -> 100 checked, 0 mismatches, exit 0.
- `python3 tests/browser_arena.py --port 8150 --cdp-port 9360 --shots $S/shots_b5` -> 128 checks,
  0 failed, exit 0.
- No own server or Chrome left running.

### A2 final verification (orchestrator, 2026-11-14)
- `arena verify --lang all --strict`, two runs: **OK 217, BAD 0, SKIP 3, MISSING 0**, exit 0 both times
  (120 CUDA + 97 Triton; 091/092/099 are CUDA-only by design). Triton tiers identical on both runs.
- Open item (pre-existing CUDA naives, not A2 work): two CUDA naive ratios sit on a tier limit and flipped tier
  between runs: 034 row-argmax (2.49x vs 2.50x, bronze/slow) and 066 dequantize-int4 (4.99x vs 5.01x, slow/very
  slow). Verify still passes (naive below gold); fix the margin in phase Z.


## Phase M0 (2026-11-14)

The Metal runner, the M01 template puzzle and the Mac setup path are in place.
Metal itself has **not been run**: this machine is Linux + NVIDIA, so the
Objective-C++ driver and M01 are unverified until the owner runs
`python3 pz.py verify --track metal` on the Mac.

### What was built

- `checker/harness_metal.h`: a header-only Objective-C++ host harness. It mirrors
  `harness.cuh`'s `@@PZ` event protocol (device, plan, test, perf, fatal,
  compile_error, done), compiles the learner's `.metal` file at run time with
  `-[MTLDevice newLibraryWithSource:options:error:]`, binds shared-storage
  buffers with `setBuffer:offset:atIndex:`, and dispatches with
  `dispatchThreads:threadsPerThreadgroup:`. Outputs have 1024-element guard
  zones filled with 0xA5. GPU time comes from
  `MTLCommandBuffer.GPUStartTime/GPUEndTime`; benchmarks use a warm-up and the
  median. Compiler lines `program_source:L:C: error: ...` are rewritten to
  `your_code.metal:L:C` and parsed into diagnostics.
- `checker/runner.py`: `compile_metal` (one cached `xcrun clang++` build of
  `test.mm`), `run_metal` (child process, same timeout/capture rules as the
  other runners), `check_metal` (Compile Error, Time Limit Exceeded, Runtime
  Error, Wrong Answer, Memory Error, Rule Violated, Accepted), reference timing
  cached per Mac device, and an optional validation pass with
  `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`. Memory points come from the
  guard zones (partial check); races are reported as **not checked**.
- `checker/system.py`: the Metal probe now needs macOS arm64, `xcrun` and
  `clang++` from the command line tools, and a Metal device. The offline
  `metal` compiler is optional. Details include the macOS version, chip,
  `xcrun`, `clang++`, offline compiler and device. `metal_selftest` compiles
  and runs one tiny kernel and returns one step per action.
- `pz.py`: `doctor` prints the Metal details, `doctor --metal-selftest` prints
  the step list (and exits 1 when Metal is unavailable), and startup now
  requires Python 3.9 or newer with a one-line fix. The device line for
  non-CUDA tracks no longer assumes `sm_`.
- `checker/lint.py`: fenced code blocks are excluded from the `[[term]]`
  glossary-link scan, so MSL's `[[buffer(0)]]` attributes are not mistaken for
  term links. All three tracks' lint still passes.
- `puzzles_metal/m01_map/`: `meta.json`, standard-2 `lesson.md`, `starter.metal`,
  `solution.metal` and `test.mm` for Map. Tests: 4, 32, 1000 (a
  non-multiple of the threadgroup size) and 65537 elements, plus a 4,194,304
  element benchmark. Rules require `kernel void add_ten(` and
  `thread_position_in_grid`.
- `docs/METAL_SETUP.md`, linked from `README.md` and `docs/README.md`.
- `tests/test_metal.py`: build-command construction, compiler-line mapping,
  a fake child that prints the protocol (accepted, compile error, crash,
  timeout), every verdict path, simulated Mac detector cases, the doctor
  self-test, the Python floor, and M01's files/lesson.

### Design choices and deviations

- The harness is a header, not a separate `.mm`: no extra translation unit is
  needed and a puzzle's `test.mm` remains the only host source.
- The device probe uses `system_profiler` for the device name; the real
  end-to-end check is `doctor --metal-selftest`, which compiles and runs a
  kernel through the same APIs as the harness.
- Validation is an optional second run, enabled by `metal_validation` in a
  puzzle's meta (M01 enables it). Only error/failure/assertion-looking
  validation lines mark the memory check dirty; ordinary validation chatter
  is not treated as an error.
- The memory score is guard zones + unchanged inputs, not a complete memory
  sanitizer. The report says "partial", and races are always listed as not
  checked.

### Python floor and Mac readiness

Python **3.9** is the floor. A static `ast.parse(..., feature_version=(3, 9))`
sweep over the repository found no newer syntax; the only annotation that
would have failed at definition time (`tests/test_arena_export.py`) gained
`from __future__ import annotations`. `pz.py` now exits early with the message
"GPU Dojo needs Python 3.9 or newer" and names the macOS fix. The startup,
serve, list and doctor paths do not use `/proc`, hard-coded `/root` or `/tmp`
paths, `xdg-open`, or Linux-only commands; `nvidia-smi` is only probed for
CUDA and `/api/gpu` already returns `unknown` when it is absent.

### Checks (Linux + NVIDIA; Metal not executed)

- `python3 -m unittest discover -s tests` -> 161 tests OK, exit 0.
- `python3 pz.py verify` -> CUDA **23 OK / 0 BAD**, exit 0.
- `python3 pz.py verify --track triton` -> **16 OK / 0 BAD**, exit 0.
- `python3 pz.py arena verify --lang all 1 31 48` -> **6 OK / 0 BAD**, exit 0.
- `python3 pz.py lint-lessons --track cuda|triton|metal` -> 23 / 16 / 1
  lessons, all standard 2, 0 failing.
- `tests/browser_arena.py --port 8150 --cdp-port 9360` -> 128 checks, 0 failed.
- `tests/browser_lessons.py --port 8151 --cdp-port 9361 --skip-runs` -> 14,332
  checks, 0 failed; it includes M01 and checks the blocked-run banner on Linux.
- `pz.py doctor` -> exit 0 with a Metal section; `pz.py doctor --metal-selftest`
  on Linux -> exit 1 with the Linux arm64 reason and no compile attempt.
- `pz.py verify --track metal` on Linux -> exit 1 with the same reason, no
  crash.
- No own server or Chrome left running (8150/8151/9360/9361 free).

### Apple API calls to check on the Mac

These are the calls where a small API difference would matter: `MTLDevice.hasUnifiedMemory`,
`MTLCommandBuffer.GPUStartTime` / `GPUEndTime`, `MTLCommandBuffer.status == MTLCommandBufferStatusError`,
`-[MTLDevice newLibraryWithSource:options:error:]` (deprecated in newer SDKs but present),
`MTLCompileOptions.fastMathEnabled`, `-[MTLComputeCommandEncoder setBuffer:offset:atIndex:]`
(offset alignment), `dispatchThreads:threadsPerThreadgroup:`,
`dispatchThreadgroups:threadsPerThreadgroup:`, `MTLComputePipelineState.maxTotalThreadsPerThreadgroup`,
and `MTLResourceStorageModeShared`. Nothing else in the driver is new.

### Owner's short path

```sh
xcode-select --install
cd ~/gpu-dojo
python3 pz.py doctor
python3 pz.py doctor --metal-selftest
python3 pz.py verify --track metal
python3 pz.py serve
```

Then open <http://127.0.0.1:8000>, choose Metal, and solve M01. Full details and
what to paste back on failure are in `docs/METAL_SETUP.md`.

### M0 review fixes

- **Detector (`checker/system.py`):** the Metal track no longer depends on the
  localized text of `system_profiler`. `can_run` comes from macOS + Apple
  Silicon + `xcrun --find clang++` (the selftest is the end-to-end proof). The
  GPU name is read from `system_profiler -json SPDisplaysDataType`
  (`sppci_model` / `_name`), falling back to `Apple GPU`; a profiler timeout
  (45 s limit) is reported explicitly and does not block the track. A Rosetta
  or Intel Python (`x86_64` process) is accepted on an M-series Mac when
  `sysctl -n hw.optional.arm64` prints 1; the arch stays in the details and
  reason.
- **Validation (`checker/runner.py`):** the debug-layer patterns now include
  `failed assertion`, `validate[A-Za-z]+:`, `-[MTL...` and `Metal Validation`.
  A non-zero validation run keeps the last ~20 non-`@@PZ` lines as the report,
  SIGABRT (`rc == -6`) is worded "Metal API validation stopped the program",
  and a dirty memory result always has a non-empty explanation.
- **Host build (`checker/runner.py`):** `compile_metal` runs `metal_clangxx`
  first (its timeout is caught), and a missing/broken toolchain gets its own
  message. `test.mm` is blamed only when the log does not contain a toolchain
  signature (`xcrun: error`, `unable to find utility`, license, SDK, invalid
  developer path); those get `xcode-select --install` or
  `sudo xcode-select --reset` guidance. Runtime compile diagnostics fall back
  to the tested `parse_metal_diagnostics` when the harness sends none.
- **Docs / lesson:** the license advice now says
  `sudo xcodebuild -license accept` applies only to full Xcode; the setup doc
  also offers `git clone <your repo URL>` and notes that a clone has no
  `workspace/`. M01 now says the harness passes a threadgroup size of 64
  (capped by the pipeline maximum) and that `dispatchThreads` only makes the
  last threadgroup partial. The harness comment records that every test must
  call a check (benchmark-only tests included).
- **Tests:** added simulated localized JSON profiler output, profiler timeout,
  Rosetta x86_64, Intel rejection, validation assertion/SIGABRT and non-zero
  tails, `metal_clangxx` timeout, host-build toolchain hints, and the
  diagnostics fallback. `python3 -m unittest discover -s tests` -> **171 tests
  OK**, exit 0; `pz.py lint-lessons --track metal` -> 1 lesson, standard 2,
  0 failing. `pz.py doctor` -> exit 0 with a clear Linux reason;
  `pz.py doctor --metal-selftest` on Linux -> exit 1 with the same reason and
  no crash. No GPU runs were made for these review fixes.
