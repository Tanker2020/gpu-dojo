# Progress

## Phase 1: Chapter 1 + p01 lesson (done)

- Added `lesson.md` for p01 and complete puzzles p02_zip, p03_guards, p04_map_2d, p05_broadcast, p06_blocks, p07_blocks_2d (meta, lesson, starter, solution, test).
- Added `.gitignore` (build/, workspace/, __pycache__/).
- Verified: `python3 pz.py verify 1 2 3 4 5 6 7` -> all OK (solutions 100 and solved; starters compile, score 0).
- Buggy variants checked with `pz.py check --file`:
  - p03 without the guard: all three tests fail with the "Out-of-bounds write" canary message, and compute-sanitizer memcheck reports `Invalid __global__ read ... N bytes after the nearest allocation` with kernel line and thread.
  - p07 with rows/cols swapped: all tests fail with diffs ("values are wrong ... 0xA5 fill pattern: never written?"); memcheck is clean (the writes stay in bounds), so only the diff reveals it.
- Deviations: none to the harness/runner contracts. The `verify` naive.cu extension is deferred to Phase 4 per the plan.
- Not done / unverified: lessons' `diagram` and `explorer` blocks are not yet rendered (frontend is Phase 2). Harness wording nit: the canary message says "about 0 element(s) past the end" for the first stray element (off-by-one in wording, left unchanged).

## Phase 2: web app (done)

- Added `web/`: `index.html`, `style.css`, and five scripts loaded in order: `util.js` (DOM helper `h()`, fetch helpers), `markdown.js` (markdown renderer, CUDA highlighter, ```diagram and ```explorer renderers), `editor.js` (CodeMirror 5 / textarea adapter), `results.js` (result panel, diff grids), `app.js` (routing, home, puzzle page, save/run, resizable panes). No build step, no frameworks. No changes to `server.py`, the harness, runner or puzzles.
- Implemented per §6: home (intro, scoring, CLI hint, GPU card, overall progress, chapter cards with badges), puzzle page (collapsible sidebar, draggable vertical/horizontal dividers remembered in localStorage, lesson + hints one at a time + solution behind inline confirms + "Copy into editor" confirm, editor with Run / Reset (inline confirm) / Save, 800 ms autosave, Ctrl/Cmd+Enter and Ctrl/Cmd+S, results panel, prev/next). Stacks vertically below 900px. No `alert/confirm/prompt`.
- Results panel: score + breakdown bar, solved state, compile log with `your_code.cu(NN)` links and editor line marks (gutter + background), rules, test accordion (failures open; expected/actual diff grids honouring `shape`/`origin` with index headers, mismatches in red, `bad` table, `shows` grids, not_run/skipped greyed), stdout, fatal/timeout banners, sanitizer reports (collapsible, `your_code.cu:NN` / `user_kernel.cu:NN` are links), perf table with tier badges. The perf table and `skipped` reason text are written against the §4 contract but could not be exercised (no puzzle with perf exists yet).
- Verified (server started with `pz.py serve`, headless Google Chrome 156 installed from the .deb and driven over the DevTools protocol with a tiny stdlib websocket client): all API routes and static files return 200 (404 for unknown puzzle/route); POST /run with a compile error (line 1 marked in the editor, log link jumps), the p03 starter (3 failing tests open, diff grids, 156 red cells) and the p03 solution (100/100, "Solved!", next-puzzle link); all 7 lessons render with no raw markdown leftovers and no JS errors; p03/p04/p06/p07 explorers hover correctly (including the overhang "needs a guard" case in p07); double-click on Run sends one request; hints, solution reveal and copy confirms; reset; autosave; divider drag persists to localStorage; no horizontal scroll at 400px width; CodeMirror fallback tested by blocking cdnjs (textarea editor, Tab inserts 4 spaces, Ctrl+Enter runs, error line highlighted in gutter and body, jump link focuses editor).
- Unverified: Firefox/Safari; touch (tap) on the explorer is wired through `click` but only mouse events were simulated; the perf table; the sanitizer-report links with a real report (only the clean case was seen).
- Environment note: the container has no sans-serif fonts, so screenshots show the monospace fallback and missing-glyph boxes for the check mark / play symbols; on a normal machine the system UI font is used.

## Phase 3: Chapter 2, shared memory (done)

- Added p08_shared_reverse, p09_pooling, p10_dot_product, p11_conv1d, p12_prefix_sum, p13_prefix_sum_blocks, p14_row_sum (meta, lesson with ```diagram blocks, starter, commented solution, test), per §5/§7 signatures, constants (`TPB`, `MAX_CONV`), launch configs and `"sanitizers": ["racecheck", "synccheck"]`. Rules: `__shared__` and `__syncthreads` required everywhere; atomics forbidden in p10, p12, p13, p14. Every lesson explains `__syncthreads` and "guard the work, not the barrier".
- Verified: `python3 pz.py verify` (all 14): every solution scores 100 and is solved, every starter compiles and is not solved; each puzzle takes about 3.7 s. Heavy tests: p08 size 8192, p09 size 10000, p11 size 10000, p13 size 65536, p14 512x4096 (skipped under the sanitizers). Non-heavy tests still cover partial blocks, non-power-of-two sizes and multi-block cases.
- Deviations: extra non-heavy tests were added (p11 `a 40, b 8`; p13 `3000`; p14 `10 x 300`) so the sanitizer runs exercise multi-block and long-filter cases; p13 65536 and p08 8192 are heavy. `launch_info` is called without the smem argument, because it labels that value "dynamic shared mem" and these kernels use static `__shared__`.
- Deliberate-bug checks (`pz.py check <n> --file`, variants in the scratchpad `phase3/`):
  - p08 without `__syncthreads()`: all tests PASS (the 8 threads are one warp, in lockstep), but racecheck reports `8 shared-memory hazard(s): 0 error(s), 290 warning(s)`, e.g. `Warning: (Warp Level Programming) Potential RAW hazard detected at __shared__ 0x1c ... Write Thread (7,0,0) ... user_kernel.cu:11 / Read Thread (0,0,0) ... user_kernel.cu:17`. Sanitizer points are lost (they are warnings, but the runner treats any hazard as not clean) and the missing-barrier rule fails (score halved). No redesign was needed. The lesson says explicitly that tests can pass anyway.
  - p12 Hillis-Steele without the read/write barrier (and a fully naive in-place `x[t] += x[t-o]`): tests PASS by luck, racecheck reports `Error: Potential WAR hazard ...` (2014 errors for the missing barrier; 5869 errors + 12012 warnings for the naive version). The lesson quotes this.
  - p10 with `__syncthreads()` inside `if (t < stride)` (all barriers conditional): everything passed and synccheck was clean. Reason: threads that skip the barrier simply run ahead and exit, and exited threads are not waited for. An early `return` before the barriers also passed, again with clean synccheck. A barrier reached only by threads `t < size` followed by unconditional barriers in the loop DID deadlock: `Timed out after 30s. A kernel probably never finishes: an infinite loop, or a __syncthreads() that not every thread in the block reaches (deadlock).`; all tests are shown as "not run" and the sanitizers are skipped. The lesson therefore describes the result as "may hang, may give wrong data, or appear to work (exited threads are not counted)" rather than promising a hang or a synccheck error. Cost of a hang: 30 s timeout.
  - p09 with the left halo not loaded (stored 0): size 8 passes, size 20 fails `out: 4 of 20 values are wrong (max error 9). First: out[8] expected 8 but got 5`, size 10000 fails `2367 of 10000 values are wrong`; sanitizers clean (it is a logic bug).
- UI check of sanitizer reports (was unverified in Phase 2): ran the p08 no-sync variant through the web app in headless Chrome. Result panel shows `Not solved yet`, the racecheck section open with `✘ racecheck 8 shared-memory hazard(s) ...`, and `user_kernel.cu:NN` rendered as links. Clicking `user_kernel.cu:11` moved the editor cursor to line 11 (`if (i < size) tile[t] = a[i];`, the write). No JS errors. All seven new lessons render with no raw markdown and no JS errors. Screenshots: scratchpad `phase3/p08_racecheck_ui.png` (and `phase3/lesson_p08.png` ... `lesson_p14.png`).
- web/ bug found and fixed: sanitizer report blocks used `white-space: pre`, so the long `... in user_kernel.cu:NN` part (and its link) sat off-screen to the right behind a horizontal scrollbar. Added `.san pre.log { white-space: pre-wrap; overflow-wrap: anywhere; }` to `web/style.css`. No other web or checker changes.
- Unverified: the p10 divergent-barrier behaviour is hardware/compiler dependent (observed on sm_89, CUDA 13.4 only); synccheck never flagged any of my variants (its timeout path is skipped by the runner). Lesson numbers for memory latencies/sizes are approximate. `workspace/` was deleted after the checks.

## Phase 4: Chapters 3-4, matmul and warps (done)

- Added p15_matmul_naive, p16_matmul_tiled, p17_warp_sum, p18_reduce_sum, p19_filter (meta, lesson with ```diagram blocks, starter, commented solution, test; `naive.cu` for p16, p18, p19), per §5/§7 signatures, constants (`TILE 16`), launch configs, tolerances and rules. Perf puzzles use `"scoring": {"tests": 50, "sanitizer": 20, "perf": 30}`, benchmarks only inside heavy tests (names `1024x1024x1024`, `16M floats`), and `racecheck`/`synccheck` where shared memory is used (p16, p18, p19).
- `pz.py verify` extension (only change to runner-side code; the harness and `checker/runner.py` are untouched): if a puzzle has `naive.cu`, it is checked too and must (a) compile and pass every test and (b) have a strictly lower perf score than the reference solution's. The verify line now ends with `| naive=ok perf=<naive>/<solution> tier=<tier> ratio=<x>`. A naive kernel that violates a rule (e.g. no `__shared__`) is still fine for verify; only compile/tests/perf score are compared.
- Verify (all 19): every line OK. Perf puzzles were run twice, the second time after deleting `build/ref_perf.json` (fresh reference timings): identical outcomes.

| puzzle | reference | naive | naive tier |
|---|---|---|---|
| p16 1024^3 | 0.614 ms, 3495 GFLOP/s | 0.800 ms, 2686 GFLOP/s | silver (1.30x), perf 22.5/30 |
| p18 16M floats | 0.107 ms, ~624 GB/s (peak ~672) | ~24 ms, 2.8 GB/s | very slow (0 tier, 220-240x), perf 0/30 |
| p19 16M floats | 0.165 ms | 0.30 ms | bronze (1.83x), perf 15/30 |

- Decisions and deviations:
  - **p16:** a plain 16x16 shared-memory tile is only 1.3x faster than naive at 1024^3 (the Ada L1 catches much of the reuse). I measured 1024/2048/4096 in a scratch program: naive/tiled = 1.30/1.56/1.46, so a bigger benchmark does not help; a 4x4-per-thread register-tiled kernel (64x64 block tile) is 4.3-4.9x faster than the tiled one. The block shape is fixed by the spec (TILE x TILE), so I kept the reference as the plain tiled kernel the lesson teaches (gold is reachable by the technique taught) and kept the bench at 1024^3. Naive scores silver, which is strictly lower, stable at 1.30x over 4 runs; the margin to the gold line (1.15) is modest. The lesson says this honestly and mentions register tiling (about 4-5x) in Going deeper. The p16 CPU check uses full double-precision matmul at 512^3 and 1024^3 (about 2 s of CPU).
  - **p19:** with the spec's warp-aggregated reference the naive kernel ALSO scored gold (ratio 0.99): nvcc automatically rewrites `atomicAdd(count, 1)` under a branch into a warp-aggregated atomic. So the reference is now **block-aggregated**: ballot/popc per warp, per-warp counts in shared memory, one `atomicAdd` per block (0.165 ms vs 0.30 ms for warp-aggregated, 1.84x; near the bandwidth limit). The lesson teaches the ballot/popc/shfl warp-aggregation first (steps 1-2), then the block level (step 3), and states the compiler behaviour honestly. A learner who only does warp aggregation gets bronze (65/100 total, still "solved"). p19 therefore has `__shared__`/`__syncthreads` in the reference but no rule requiring them (the spec only requires `__ballot_sync`); racecheck/synccheck were added.
  - **p18:** data for the 300000 and 1<<20 tests has a slightly positive mean (`rand_floats(-0.9, 1)`), because with zero-mean data a kernel lacking the grid-stride loop passed the 300000 test by chance (the dropped chunk happened to sum to about zero, inside the `1e-5*sum|x|` tolerance). The 16M benchmark test keeps zero-mean data: a plain sequential float `atomicAdd` of a large positive total (naive) accumulates rounding error larger than the tolerance (observed error 1159 vs allowed ~85 on 835399), which would make naive "fail" for a numerical reason. (That is a real effect and a decent lesson fact, but the lesson does not elaborate on it.)
  - The test sizes follow §7, plus extra non-heavy cases (p15 40x24x50, p19 5000, p18 300000 and 1<<20). `1<<20` for p18 is non-heavy (racecheck handles it in a couple of seconds). p15 has no rules.
- Deliberate-bug checks (variants in the scratchpad `phase4/`):
  - p16 without the second `__syncthreads()`: not just a racecheck catch, the results are wrong here: 16x16, 33x47x29 and 128x96x64 pass, 512^3 fails (`C: 34116 of 262144 values are wrong (max error 4.36717). First: C[84][160] expected 1.04276 but got 0.740069`) and 1024^3 fails; racecheck: `8 shared-memory hazard(s): 161474 error(s), 157762 warning(s)`, `Potential WAR hazard detected at __shared__ 0x0 ... Read Thread (15,0,0) ... user_kernel.cu:23 / Write Thread (0,0,0) ... user_kernel.cu:18` (the read in the dot-product loop vs the next iteration's tile write). Sanitizer points lost.
  - p17 with an early `return` for `i >= size` before the full-mask shuffle: all four tests PASS (100/100), memcheck and synccheck are clean. It is documented undefined behaviour that happens to work on sm_89/CUDA 13.4 (exited lanes just don't take part in the shuffle). The lesson says this honestly instead of claiming it fails.
  - p18 without the grid-stride loop (`if (i < size) sum += a[i]` once): 1000 passes, the other three fail with `out: 1 of 1 values are wrong (max error 1893.7). First: out[0] expected 14443 but got 12549.3` (300000), `expected 52959.2 but got 13560.7` (1<<20), `expected -3644.79 but got -191.944` (16M); sanitizers clean.
  - p15 with A read column-major (`A[k*M + row]`): all 4 tests fail with diffs, e.g. `C: 561 of 561 values are wrong ... First: C[0][0] expected -0.464913 but got -0.548132`; memcheck clean.
  - p19 with only warp-level aggregation: correct, bronze (see above).
- UI check of the perf table (never exercised before): server + headless Chrome, p16 solution and p16 naive run through the UI (also p18 solution/naive). Rendered: `1024x1024x1024 | 0.614 | 3495.3 GFLOP/s | 0.614 | 1.00x | gold` and `0.800 | 2685.2 GFLOP/s | 0.614 | 1.30x | silver`; p18 shows `624.3 GB/s ... gold` and `2.8 GB/s ... 225.56x very slow`. No JS errors. Lessons p15-p19 render without raw markdown.
  - web/ bugs fixed: (1) the perf table was wider than the results panel at 1280x900, so the tier badge was clipped behind a horizontal scrollbar: shortened the header ("ref ms"), reduced cell padding, `white-space: nowrap` on cells (`web/style.css`, `web/results.js`). (2) The tier "very slow" produced two CSS classes (`very`, `slow`) and only worked by accident; it is now `tier very-slow` with an explicit style (shown red).
  - Screenshots: scratchpad `phase4/p16_solution_perf.png`, `phase4/p16_naive_perf.png`, `phase4/p18_solution_perf.png`, `phase4/p18_naive_perf.png`, lessons `phase4/lesson_p15.png` ... `lesson_p19.png`.
- Unverified / uncertain: the p16 naive-vs-reference margin (1.30x vs the 1.15 gold line) is modest and the GPU also drives a display; the naive tier was identical in 6 runs here. p17 early-return behaviour and the nvcc atomic-aggregation behaviour (p19) are compiler/hardware dependent (sm_89, CUDA 13.4). Lesson numbers (bandwidth, speedups) are measured on this card only. `workspace/` deleted after the checks.

## Phase 5: Chapters 5-6, memory performance and real kernels (done)

- Added p20_transpose, p21_histogram, p22_softmax, p23_wmma_gemm (meta, lesson with ```diagram blocks, starter, commented solution, `naive.cu`, test) per §5/§7: signatures, constants (`TILE 32`, `BLOCK_ROWS 8`), launch configs, tolerances (p22 `1e-6/1e-4`, p23 `5e-2/1e-2`), scoring 50/20/30. Benchmarks only in heavy tests with stable names: `4096x4096`, `16M random` + `16M skewed`, `1024x4096`, `2048x2048x2048`. p20/p21/p22 use racecheck+synccheck; p23 uses memcheck only (no shared memory; the plan did not ask for more). No changes to the harness, runner, `pz.py` or `web/`.
- Verify: all 23 OK (output in scratchpad `phase5/verify_all.txt`); perf puzzles 16 18 19 20 21 22 23 re-run after deleting `build/ref_perf.json` (`phase5/verify_perf2.txt`): same outcomes.

| puzzle | reference | naive | naive tier |
|---|---|---|---|
| p20 4096^2 | 0.23 ms, ~575 GB/s (plain copy 0.22 ms, ~610) | 0.68 ms, ~196 GB/s | slow (2.97x), perf 7.5/30 |
| p21 16M random | 0.034 ms (~495 GB/s) | 3.9-4.1 ms | very slow (118-124x), 0/30 |
| p21 16M skewed | 0.034 ms | 7.7-7.9 ms | very slow (225-242x) |
| p22 1024x4096 | 0.033 ms (~1 TB/s: 32 MB working set sits in the 48 MB L2) | 0.74 ms | very slow (22x) |
| p23 2048^3 | 0.92-0.94 ms, ~18.7 TFLOP/s | ~7.0 ms, ~2.45 TFLOP/s | very slow (7.8x) |

- Decisions and honest findings:
  - **p20 padding:** the tiled kernel WITHOUT the `+1` padding is as fast as with it: 0.2301-0.2321 ms vs reference 0.2302 ms, gold in 3 of 3 runs (scratch program, 4096^2: copy 0.219, naive 0.684, nopad 0.2355, pad 0.2345 ms; 8192^2: 0.887 / 2.82 / 0.986 / 0.995). The kernel is DRAM-bound and the 32-way shared-memory conflict is hidden by other warps. The lesson says so, explains the conflict in theory, and says the perf tier is decided by coalescing (naive 3x slower). Padding stays in the reference and hints as good practice.
  - **p21:** reference is the block-privatized shared histogram. It is equally fast on random and skewed input (0.034 ms both); naive is 2x slower on skewed than random (3.9 vs 7.7 ms). The perf score is the average of the two benchmark tiers (runner behaviour, unchanged). A test (`300000`, non-heavy) was ADDED to the §7 list, because with 100000 elements the grid is only 391 blocks (<512) and a missing grid-stride loop would pass every non-heavy test (found by testing that variant; it then fails only the heavy tests).
  - **p22:** `__expf` instead of `expf`: identical time (memory-bound); the lesson says so. Test `3 x 300` with values in `[-300,-200]` was ADDED: a "running max starts at 0" bug passed the [-100,100] test (every such row has a positive max) and fails the new one. The reference stores `exp(x-m)` into `out` in pass 2 and scales it in pass 3. No rules in meta (the plan names none).
  - **p23:** `wmma` compiles with the harness flag `-arch=native` on sm_89 (the reference also runs, 18.7 TFLOP/s). The reference loads fragments straight from global memory (the lesson's algorithm), no shared-memory staging; that is far from tensor-core peak, which the lesson says. The CPU expected values use an i-k-j double loop (the naive i-j-k took the p23 verify to 47 s). `__half` data in `DBuf` worked with no harness change.
- Deliberate-bug checks (variants in scratchpad `phase5/`):
  - p20 without `__syncthreads()`: all 4 tests FAIL (`out: 10 of 35 values are wrong ... First: out[5][0] expected 6 but got 0`); memcheck clean, racecheck: `Error: Potential RAW hazard detected at __shared__ 0x228 ... Write Thread (6,4,0) ... user_kernel.cu:14 / Read Thread (4,6,0) ... user_kernel.cu:28` (and the run reports racecheck "timed out" because of the huge report; the points are lost anyway). Block indices not swapped in the output tile: 5x7 passes (single tile), the other three fail (`2113 of 2145 values are wrong ... out[0][0] expected 1 but got 2081`).
  - p21: no second barrier (before the merge): all tests fail (`bins: 52 of 256 values are wrong`, `total count: the bins add up to 36, expected 100`). Non-atomic `local[v] += 1`: all fail, racecheck `8 shared-memory hazard(s): 666169 error(s)`, `Potential WAR hazard`. **No first barrier (zeroing vs counting): passes all tests and racecheck/synccheck are clean** (shared-memory atomics are not reported against the plain zeroing write); it is undefined behaviour that happens to work, and the lesson says so ("tools do not necessarily flag it"). No grid-stride loop: fails `300000` (`the bins add up to 131072`...) plus the two heavy tests.
  - p22 without max-subtraction: fails the [-100,100] test (`out: 236 of 4000 values are wrong (max error inf). First: out[0][11] expected 0.0118869 but got nan`) and the all-negative test (`900 of 900 ... expected 2.18799e-41 but got nan`). Missing barrier between the two uses of the scratch array: tests pass, racecheck `8 shared-memory hazard(s): 487 error(s)`, `Potential RAW hazard at __shared__ 0x4` (score 80, sanitizer points lost). Max initialised to 0: only the new `3 x 300` test catches it.
  - p23 without skipping out-of-range warps: 16x16x16 fails (`C bounds: Out-of-bounds write! Something wrote after the end of C`), 48x80x32 fails (`C: 498 of 3840 values are wrong (max error 7.33991). First: C[1][0] expected 1.18035 but got -2.85244` plus the same bounds message; the column overflow overwrites the start of the next row); memcheck: `18 error(s)`, `Invalid __global__ read of size 4 bytes`. Skipping only the row check (`if (row0 >= M) return`): still fails the same way (`14 error(s)`, and a sticky `cudaErrorLaunchFailure`). B declared `col_major`: wrong results in every test, sanitizers clean.
- UI check (server + headless Chrome, PIDs killed afterwards): all 4 lessons render without raw markdown or JS errors (diagram counts 3/3/2/3). p21 solution and naive run through the UI: perf table shows `16M random 0.034 496.5 GB/s 0.034 1.00x gold`, `16M skewed ... gold` and `4.117 4.1 GB/s 0.034 121.84x very slow`, `7.946 2.1 GB/s 0.034 235.15x very slow` (two benchmark rows per run, no layout problem). Screenshots in scratchpad `phase5/`: `p21_solution_perf.png`, `p21_naive_perf.png`, `lesson_p20.png`, `lesson_p21.png`, `lesson_p22.png`, `lesson_p23.png`.
- Unverified / uncertain: lesson numbers are for this card only and some are from scratch programs (p20 table, p22 `__expf`); the p22/p21 references run partly out of the 48 MB L2 (benchmark repeats on a resident working set), so their GB/s exceed or approach DRAM peak. The p21 "same-address atomics may still serialise" remark is not measured. Racecheck timing out on the p20 no-sync variant is a symptom of the huge report, not checked further. `workspace/` deleted after the checks.

## Phase 6: polish (done)

### Changes and reasons

1. **Sanitizer filename consistency.** `compute-sanitizer` prints only the basename (`user_kernel.cu:NN`), and `_clean_paths` only replaced the full path. `_clean_paths` (checker/runner.py) now also rewrites the bare `user_kernel.cu` to `your_code.cu`, so compile diagnostics and sanitizer reports use one name. `web/results.js` `SRC_REF_RE` is now `/your_code\.cu[:(](\d+)/g` (it matched both names before; the old name can no longer occur). Lessons p03, p08, p12 that quoted `user_kernel.cu:NN` now say `your_code.cu:NN`. Verified with a racy p08 variant (`__syncthreads()` removed, scratchpad `phase6/p08_nosync.cu`) through `python3 pz.py check 8 --file ...` (every location reads `... in your_code.cu:11` / `:18`) and in headless Chrome: the report contains no `user_kernel`, the links read `your_code.cu:11/18`, and clicking `:18` puts the editor cursor on line 18.
2. **Sanitizer timeout UX (p20).** Cause found by running racecheck on the buggy p20 variant (no `__syncthreads()`) test by test (`--only`): `5 x 7` 0.5 s, `33 x 65` 1.2 s, `1000 x 777` > 100 s (killed). The 800 tiles of the third test generate a huge hazard volume (the `--print-limit 8` only limits what is printed, not what racecheck has to track), so one big non-heavy test made racecheck run into the 180 s timeout. Fixes: (a) p20's `1000 x 777` test is now **heavy** (still run normally, skipped under the sanitizer) and a smaller non-heavy `170 x 130` test (6 x 5 tiles, non-square, non-multiple of 32) was added; points 20/30/15/15/20, so total is still 100 and no check is weakened (the bug is still caught by the other tests, and racecheck still sees multi-tile, partial-tile launches); (b) runner: `RACECHECK_TIMEOUT = 60` s for racecheck (memcheck/synccheck keep 180 s) and a timeout now reports `racecheck timed out. This usually means your kernel produces a very large number of shared-memory hazards (a missing or misplaced __syncthreads() is the usual cause). Fix the hazards reported below first, then run again.` (other tools: `<tool> timed out after Ns. Look for an infinite loop or a barrier that not every thread reaches.`) with the partial report appended. **Before: 183 s** (`time python3 pz.py check 20 --file phase5/p20_nosync.cu`, racecheck "timed out", no usable report). **After: 12.3 s**, racecheck reports `8 shared-memory hazard(s): 84977 error(s), 9092 warning(s)` with `Potential RAW hazard ... your_code.cu` locations. Lesson p20's test list updated. Other puzzles' deliberate-bug variants from Phases 3-5 had never timed out.
3. **Benchmarks that fit in L2 (48 MB).** Working sets: p16 3 x 4 MB (compute-bound, left alone), p18 64 MB read (OK, ~620 GB/s), p19 64 MB in + ~32 MB out (OK, 0.165 ms), p20 128 MB (OK), p23 compute-bound (left alone). Changed:
   - **p21:** benchmark input `1 << 24` (16 MB) -> `1 << 26` (64 MB), names `64M random` / `64M skewed`. Reference 0.034 ms -> **0.270 ms** (~248 GB/s; it is now limited by 1-byte loads plus the shared-atomic rate, not DRAM, so below the 672 GB/s peak; the lesson says so). Naive 3.9 / 7.7 ms -> **15.4 / 34.7 ms**. Ratios 56-62x / 114-120x, tier very slow, perf 0/30; the reference is gold.
   - **p22:** benchmark `1024 x 4096` (32 MB working set, "~1 TB/s") -> `4096 x 4096` (64 MB in + 64 MB out). Reference 0.033 -> **0.217-0.221 ms = ~610 GB/s** (about 90% of DRAM peak, plausible now); naive 0.74 -> **2.39 ms**, ratio 11x, very slow; `__expf` variant re-measured: 0.215-0.217 ms, same as the reference.
   - Lessons p21 and p22 updated (tables, GB/s discussion, L2 remark, test lists). In p22 the old "the kernel is cached in L2" caveat was replaced by a note on why the size was changed.
   - Cross-check: naive scores strictly lower than the reference for all perf puzzles in both verify runs below, and every reference is gold against its own cached timing.
4. **README.md** added at the repo root (requirements, quick start, CLI, scoring, puzzle list, troubleshooting including `PZ_ARCH`/`CUDA_HOME`, timeouts, and a maintainer section: files, `meta.json` schema, harness API, authoring guidelines, `verify`). Written from the code; every flag/env var/timeout in it was read from `pz.py`/`runner.py`.
5. **Lesson accuracy pass** (all 23 lessons re-read against their starter.cu/test.cu/meta.json; signatures, constants, launch configs, test sizes, rules and cross-references were consistent except as listed):
   - p02: "about 60 floating-point operations per float loaded" was wrong; 40 TFLOP/s / (670 GB/s / 4 B) is about **240**. Fixed.
   - p01: "a few dozen streaming multiprocessors" -> "66".
   - p03: claimed `racecheck`, `synccheck` **and `initcheck`** "all of which we will meet in the shared-memory chapter"; initcheck is never used there. Reworded.
   - p09: "the sanitizer's `initcheck` tool would complain" (unverified claim) -> says the tool exists to find such reads.
   - p18: "a few hundred blocks per SM-wave" (nonsensical) -> "a few blocks per SM (66 SMs)".
   - p21: "a few hundred blocks ... tens of thousands of atomics" -> 512 blocks, about 131,000 atomics; benchmark numbers (item 3).
   - p22: `expf` error "about 1 ulp" -> about 2 ulp (CUDA documented maximum); starter comment "inputs up to +-100" -> magnitudes up to 300 (a test uses [-300, -200]); benchmark numbers (item 3).
   - p23: "Every NVIDIA GPU since Volta has tensor cores" -> "Most ... (the GTX 16 series is the exception)".
   - p03, p08, p12: `user_kernel.cu` -> `your_code.cu` in quoted sanitizer output (item 1). p20: test list (item 2).
   - Checked and found correct: all diagram arithmetic (p10, p12, p13, p17, p19, p22), grid sizes in p06/p07, block counts in p13, hardware numbers (66 SMs, 48 MB L2, ~672 GB/s, 100 KB shared per SM / 48 KB default per block, 1536 threads/SM not used, warp 32), cross-references (p02->p15 roofline, p05->p16, p06->p18, p10->p14/chapter 4, p14->chapter 5/6, p17->p18, p19->p12-13, p20 coalescing), rules text vs `meta.json`. Known small imprecision left: the p08 sanitizer sample quotes lines 11/17 while the solution without the barrier reports 11/18 (the sample is labelled "shortened" and depends on the learner's code).

### Final verification

`python3 pz.py verify`, run 1 (warm `build/ref_perf.json` from the p21/p22 re-measure, 3m34s):

```
OK  p01_map                  solution=100 solved=True  starter=  0 compiles=True    2.8s 
OK  p02_zip                  solution=100 solved=True  starter=  0 compiles=True    2.8s 
OK  p03_guards               solution=100 solved=True  starter=  0 compiles=True    2.9s 
OK  p04_map_2d               solution=100 solved=True  starter=  0 compiles=True    2.8s 
OK  p05_broadcast            solution=100 solved=True  starter=  0 compiles=True    2.8s 
OK  p06_blocks               solution=100 solved=True  starter=  0 compiles=True    2.8s 
OK  p07_blocks_2d            solution=100 solved=True  starter=  0 compiles=True    2.8s 
OK  p08_shared_reverse       solution=100 solved=True  starter=  0 compiles=True    3.7s 
OK  p09_pooling              solution=100 solved=True  starter=  0 compiles=True    3.6s 
OK  p10_dot_product          solution=100 solved=True  starter=  0 compiles=True    3.7s 
OK  p11_conv1d               solution=100 solved=True  starter=  0 compiles=True    3.7s 
OK  p12_prefix_sum           solution=100 solved=True  starter=  0 compiles=True    3.5s 
OK  p13_prefix_sum_blocks    solution=100 solved=True  starter=  0 compiles=True    3.7s 
OK  p14_row_sum              solution=100 solved=True  starter=  0 compiles=True    3.7s 
OK  p15_matmul_naive         solution=100 solved=True  starter=  0 compiles=True    2.9s 
OK  p16_matmul_tiled         solution=100 solved=True  starter=  0 compiles=True    8.6s 1024x1024x1024=0.614ms | naive=ok perf=22.5/30.0 tier=silver ratio=1.30x
OK  p17_warp_sum             solution=100 solved=True  starter=  0 compiles=True    2.8s 
OK  p18_reduce_sum           solution=100 solved=True  starter=  0 compiles=True    4.3s 16M floats=0.106ms | naive=ok perf=0.0/30.0 tier=very slow ratio=225.62x
OK  p19_filter               solution=100 solved=True  starter=  0 compiles=True    6.4s 16M floats=0.165ms | naive=ok perf=15.0/30.0 tier=bronze ratio=1.84x
OK  p20_transpose            solution=100 solved=True  starter=  0 compiles=True    6.8s 4096x4096=0.232ms | naive=ok perf=7.5/30.0 tier=slow ratio=2.99x
OK  p21_histogram            solution=100 solved=True  starter=  0 compiles=True    2.8s 64M random=0.271ms 64M skewed=0.270ms | naive=ok perf=0.0/30.0 tier=very slow,very slow ratio=56.76x,114.59x
OK  p22_softmax              solution=100 solved=True  starter=  0 compiles=True    4.1s 4096x4096=0.219ms | naive=ok perf=0.0/30.0 tier=very slow ratio=11.02x
OK  p23_wmma_gemm            solution=100 solved=True  starter=  0 compiles=True    8.2s 2048x2048x2048=0.908ms | naive=ok perf=0.0/30.0 tier=very slow ratio=7.20x
real	3m33.952s
user	2m38.143s
sys	0m50.383s
```

`python3 pz.py verify`, run 2 after deleting `build/ref_perf.json` (3m36s):

```
OK  p01_map                  solution=100 solved=True  starter=  0 compiles=True    2.8s 
OK  p02_zip                  solution=100 solved=True  starter=  0 compiles=True    2.8s 
OK  p03_guards               solution=100 solved=True  starter=  0 compiles=True    2.8s 
OK  p04_map_2d               solution=100 solved=True  starter=  0 compiles=True    2.8s 
OK  p05_broadcast            solution=100 solved=True  starter=  0 compiles=True    2.8s 
OK  p06_blocks               solution=100 solved=True  starter=  0 compiles=True    2.9s 
OK  p07_blocks_2d            solution=100 solved=True  starter=  0 compiles=True    2.8s 
OK  p08_shared_reverse       solution=100 solved=True  starter=  0 compiles=True    3.6s 
OK  p09_pooling              solution=100 solved=True  starter=  0 compiles=True    3.6s 
OK  p10_dot_product          solution=100 solved=True  starter=  0 compiles=True    3.6s 
OK  p11_conv1d               solution=100 solved=True  starter=  0 compiles=True    3.6s 
OK  p12_prefix_sum           solution=100 solved=True  starter=  0 compiles=True    3.7s 
OK  p13_prefix_sum_blocks    solution=100 solved=True  starter=  0 compiles=True    3.7s 
OK  p14_row_sum              solution=100 solved=True  starter=  0 compiles=True    3.7s 
OK  p15_matmul_naive         solution=100 solved=True  starter=  0 compiles=True    2.9s 
OK  p16_matmul_tiled         solution=100 solved=True  starter=  0 compiles=True    8.5s 1024x1024x1024=0.614ms | naive=ok perf=22.5/30.0 tier=silver ratio=1.30x
OK  p17_warp_sum             solution=100 solved=True  starter=  0 compiles=True    2.8s 
OK  p18_reduce_sum           solution=100 solved=True  starter=  0 compiles=True    4.2s 16M floats=0.107ms | naive=ok perf=0.0/30.0 tier=very slow ratio=225.96x
OK  p19_filter               solution=100 solved=True  starter=  0 compiles=True    6.6s 16M floats=0.165ms | naive=ok perf=15.0/30.0 tier=bronze ratio=1.83x
OK  p20_transpose            solution=100 solved=True  starter=  0 compiles=True    4.4s 4096x4096=0.231ms | naive=ok perf=7.5/30.0 tier=slow ratio=2.99x
OK  p21_histogram            solution=100 solved=True  starter=  0 compiles=True    6.8s 64M random=0.270ms 64M skewed=0.270ms | naive=ok perf=0.0/30.0 tier=very slow,very slow ratio=62.49x,120.06x
OK  p22_softmax              solution=100 solved=True  starter=  0 compiles=True    4.5s 4096x4096=0.217ms | naive=ok perf=0.0/30.0 tier=very slow ratio=11.52x
OK  p23_wmma_gemm            solution=100 solved=True  starter=  0 compiles=True    8.4s 2048x2048x2048=0.955ms | naive=ok perf=0.0/30.0 tier=very slow ratio=7.38x
real	3m35.916s
user	2m39.105s
sys	0m51.418s
```

Both runs: 23 of 23 OK; the same OK/BAD outcome and tiers (p16 silver, p19 bronze, p20 slow, p18/p21/p22/p23 very slow for naive); perf numbers wiggle by a few percent only (p21 naive ratio 57-62x / 115-120x, p23 naive 7.2-7.4x).

Smoke test (server + headless Chrome, PIDs killed afterwards): the home page lists 23 puzzle cards in 6 chapters (`Threads & Indexing 0/7`, `Shared Memory & Cooperation 0/7`, `Matrix Multiplication 0/2`, `Warps 0/3`, `Memory Performance 0/2`, `Real Kernels 0/2`); p22 solution run end to end in the UI: `100/100 Solved!`, Tests 50/50, Sanitizer 20/20, Perf 30/30, 5/5 tests, memcheck/racecheck/synccheck clean, perf row `4096x4096 0.216 ms`; no JS errors. Screenshot: scratchpad `phase6/home.png` (and `phase6/p22_run.png`). `workspace/` and `build/` were deleted afterwards.

### Not done / uncertain

- Lesson numbers (GB/s, speedups) are for this one GPU. The new p21/p22 numbers were measured here and in two verify runs, not on any other card.
- The p21 reference only reaches ~250 GB/s (1 byte per thread per atomic); a 4-byte-load version would be faster and would change "gold" if the reference were improved. Left as is: the lesson teaches privatization and says so.
- The 60 s racecheck limit was chosen from the timings seen here (correct kernels take 1-3 s); on a much slower GPU a legitimate big-grid racecheck could in principle hit it. The only non-heavy tests are small, so this is not expected.
- Only p20's buggy variant was re-timed after the change; the Phase 3-5 variants for other puzzles were not all re-run.
- Python versions other than 3.12 and CUDA versions other than 13.4 were not tested.
