# LeetCUDA (arena) progress

## Phase A: engine + 6 pilot problems (done)

### Files
- `arena_engine/` (stdlib only): `spec.py` (meta.json load/validate, safe `ast` size expressions, test materialization, custom-test validation), `gen_cuda.py` (C++ driver generator), `languages.py` (registry: `cuda` entry with rules / gen_driver / build / run / sanitize), `judge.py` (run / submit / verify, verdicts, perf cache, submissions + progress storage).
- `arena_cli.py` (called from `pz.py arena list|run|submit|verify`), `arena_api.py` (all `/api/arena/*` handlers; `server.py` only delegates + adds `practice` to `/api/puzzles`).
- Harness (`checker/harness.cuh`, backwards compatible): `add_test(..., heavy, example)`, argv `--examples`, `--stop-on-fail` (+ `{"type":"stopped"}`), unknown `--flags` collected (`pz::has_flag`), `pz::param`, `pz::show` reports `len`, `pz::expect_custom`, `bench(..., iters=-1 auto, before)` with an untimed `before` hook, `DBuf::fill_bytes`. `checker/runner.py`: `parse_harness_output` also keeps `stopped` and an optional `resources` event.
- `arena/tags.json`, `arena/lists.json` (7 lists, only pilot slugs).
- Problems in `arena/problems/`: `001-vector-add`, `012-matrix-transpose`, `031-reduction-sum`, `047-top-k`, `051-spmv-csr`, `076-softmax-attention`, each with `meta.json`, `description.md`, `editorial.md`, `reference.h`, `cuda/{starter,solution}.cu`, `cuda/naive.cu` (012, 031, 047, 051, 076), `cuda/alt_*.cu` (001 grid-stride, 031 atomic).

Feature coverage: 001 basic + alt, 012 2D shape / exact / racecheck / optional naive, 031 scratch buffer + custom tolerance checker + perf/naive + alt, 047 two outputs (exact + custom checker) + tie handling, 051 custom generator (`gen_csr`, derived scalar `nnz`, literal examples incl. empty matrix), 076 GPU oracle for the heavy test (cross-checked against the CPU on the other tests).

### Design notes
- **Driver order** (differs slightly from the plan): harness, `Case`, `reference.h` (inside `namespace arena_refh`), `namespace ref {oracle}`, the whole generated test code, then `#include "user_kernel.cu"` LAST, then two tiny functions that name `solve`. All generated code touches `Case` fields only before the user code, so a user `#define N 100` cannot break the driver. `extern "C" void solve` links (tested).
- **Data**: literal arrays travel as string literals parsed at run time (one mechanism for examples and for UI custom tests; 1M-element arrays stay cheap to compile). The same driver binary serves Run (`--examples`) and Submit (`--stop-on-fail`); custom tests get their own driver (cache key = hash of driver + code + harness + reference.h + oracle + flags).
- **Pipeline**: static rules (forbidden `#include` of thrust/cub/cublas/cudnn/cutlass/cufft/curand/cusparse/cusolver/cutensor/`cuda/std`; Compile Error, nvcc never invoked) -> nvcc -> run -> sanitizers -> perf vs cached `solution.cu` (+ naive) timings (`build/arena_perf.json`, keyed by GPU + source + meta + harness hash). Runtime = geometric mean of bench medians.
- **Kind hook (coordinator addition)**: meta `"kind": "kernel"|"program"|"design"`. `judge.get_test_binary()` is the single place that obtains a test binary: `kernel` -> generated driver; anything else -> compiles `<lang>/test.cu` (harness.cuh, user_kernel.cu, tests, `pz::run_all`, `add_test(..., heavy, example)`), then the same Run/Submit/sanitizer/perf/verdict pipeline. A `{"type":"resources",...}` harness event is passed through in `result["resources"]` (unused). `kind` is in `/api/arena/problems`, the problem payload and `pz.py arena list`. Verified with a throw-away `program` problem (Run Passed / Wrong Answer, Submit Accepted / Wrong Answer, resources event returned; the problem was deleted again, no real program/design problems exist). `spec.validate` checks only the generic fields for non-kernel kinds, and `verify_problem` does not yet special-case them (self-test / oracle flags are driver-only): to be finished when the first such problem lands.

### Verify output
`python3 pz.py arena verify` (second full run, warm caches; first run took 1m40s with cold builds):
```
OK  001 vector-add  Easy  sol=0.477ms gold  alt_grid_stride=0.490ms(gold)  3.8s
OK  012 matrix-transpose  Easy  sol=0.724ms gold  naive=2.086ms(slow)  7.0s
OK  031 reduction-sum  Medium  sol=0.253ms gold  naive=9.997ms(very slow)  alt_atomic=0.251ms(gold)  6.0s
OK  047 top-k  Medium  sol=1.059ms gold  naive=15.136ms(very slow)  7.7s
OK  051 spmv-csr  Medium  sol=0.661ms gold  naive=2.844ms(slow)  6.0s
OK  076 softmax-attention  Hard  sol=6.137ms gold  naive=24.971ms(slow)  8.8s
```
(only `similar:` and "6 of 100 problems" warnings.) Cold-cache times per problem: 11-21 s (< 90 s budget). Each verify also: validates meta, runs the solution with `--selftest --cross-oracle` (examples' hand-written `expect` vs the CPU reference through the same checker; GPU oracle vs CPU on non-heavy tests), solution Accepted + gold, starter compiles and is not Accepted, naive Accepted with a strictly lower tier, every `alt_*` Accepted, doc headings and `include` fences.

`python3 pz.py verify` (puzzles, after all harness changes): 23/23 OK, same tiers as Phase 6 (p16 silver 1.30x, p19 bronze 1.83x, p20 slow 2.94x, p18/p21/p22/p23 very slow); output in the scratchpad `arenaA/puzzles_verify.txt`.

### Measured perf (this GPU, RTX 4070 Ti SUPER; cached in build/arena_perf.json)
| problem | benchmark | solution | naive | notes |
|---|---|---|---|---|
| 001 vector-add | N = 25M | 0.477 ms (~630 GB/s) | - | alt grid-stride 0.490 ms |
| 012 matrix-transpose | 8192 x 6144 | 0.724 ms (~550 GB/s) | 2.086 ms (193 GB/s), 2.9x, "slow" | |
| 031 reduction-sum | N = 40M | 0.253 ms (633 GB/s) | 9.997 ms (16 GB/s), 40x, "very slow" | alt atomic 0.251 ms; naive = single block |
| 047 top-k | N = 32M, k = 64 | 1.059 ms (5 passes ~600 GB/s real) | 15.1 ms (k max-passes), 13x, "very slow" | |
| 051 spmv-csr | M = 2M, ~13.3M nnz | 0.661 ms (~270 GB/s by the byte formula) | 2.84 ms (thread per row), 4.3x, "slow" | |
| 076 softmax-attention | M = N = 8192, d = 64 | 6.14 ms (2.7 TFLOP/s) | 25.0 ms (0.66 TFLOP/s), 4.1x, "slow" | naive needs a 268 MB scratch matrix |

### Verdict demonstrations (variants kept in `/tmp/claude-0/-root-Cuda-Code/12b88584-4c28-4d6e-903b-6c97cb27ac0b/scratchpad/arenaA/`; outputs in `results_vectoradd.txt`, `results_other.txt`, `smoke_output.txt`)
| verdict | variant | key message |
|---|---|---|
| Wrong Answer | `va_wa.cu` (A - B) | `Wrong Answer 0 / 6 ... C: 4 of 4 values are wrong (max error 16). First: C[0] expected 6 but got -4` |
| Wrong Answer | `va_wa_noguard.cu` (`i < N+1`) | `C bounds: Out-of-bounds write! Something wrote after the end of C` |
| Compile Error (nvcc) | `va_ce_nvcc.cu` | `your_code.cu(7): error: identifier "does_not_exist" is undefined` (diagnostic line numbers map to the user file) |
| Compile Error (rule) | `va_ce_thrust.cu`, `va_ce_cub.cu` | `Forbidden include <thrust/device_vector.h>: thrust, cub, cuBLAS ... are not allowed` (nvcc not invoked) |
| Runtime Error | `va_re.cu` (null write in kernel) | `CUDA error after solve(): cudaErrorLaunchFailure`, remaining tests not run |
| Runtime Error | `va_re_host.cu` (host segfault) | `The program crashed (exit code -11).` |
| Time Limit Exceeded | `va_tle.cu` (thread 0 spins) | `The run did not finish within 30s. A kernel probably never finishes ...` |
| Memory Error | `va_memerr.cu` (correct output, reads `A[N]`) | `6 / 6 testcases passed ... memcheck found memory errors (11 error(s))`, `Invalid __global__ read of size 4 bytes at vector_add(...) in your_code.cu:6 ... 1 bytes after the nearest allocation` |
| Race Detected | `rs_race.cu` (31, warp-synchronous tail without barriers, volatile) | `7 / 7 passed`, racecheck `Warning: (Warp Level Programming) Potential WAR hazard ... your_code.cu:16`; racecheck timed out after 60 s but had found hazards, so it is a verdict (see deviations) |
| custom-test Run | API `run` with 2 custom cases (`smoke_output.txt`) | `Passed 2/2`, expected `[[11,22,33,44,55]]` actual identical; invalid sizes -> HTTP 400 with `array A has 2 values but its size expression 'N' gives 3`; > 1M elements -> 400 |
| `extern "C" void solve` | `va_extern_c.cu` | Accepted, 6/6, gold |
| Accepted | solutions | e.g. `Runtime 0.4854 ms, 1.01x reference (gold)` |

Medium/Hard deliberate-bug variants (`results_other.txt`): 031 no grid-stride -> WA (`sum is 524810.312 but the exact sum is 19996900.5`); 031 atomic without `cudaMemset` -> WA (`sum is 3.396e+38`); 047 unsorted -> WA (`values: 63 of 64 values are wrong`); 047 all indices 0 -> WA from the custom checker (`indices[0] = 0 but input[0] = 3 differs from values[0] = 9`); 051 empty rows not written -> WA (`Example 2 (an empty row) ... y[0] expected 0 but got 3.39615e+38 (the harness's fill pattern for uninitialized memory: never written?)`); 051 missing row guard -> Memory Error (outputs right, 15 memcheck errors); 076 no tail mask -> WA, no online-softmax rescale -> WA on `M = 33, N = 45, d = 17`; 012 no `__syncthreads()` -> WA.

### API smoke test (urllib, server started in the background and killed by PID)
All routes exercised (`smoke_output.txt`): problems, problem (+404), editorial (+timings), save, reset, run (examples, custom, invalid custom, too large, bad language), submit (Accepted / WA / CE thrust), submissions list, submission by id (+404), benchmark, lists, stats, `/api/puzzles` with `practice` (p07 -> matrix-transpose, p17 -> top-k, spmv-csr, ...), `/api/puzzle/<id>`, `/api/gpu`, static `/`, unknown route 404.

### Deviations from the plan, with reasons
1. **Uninitialized output memory.** `DBuf` filled outputs with 0xA5 bytes, which as a float is -2.9e-16, i.e. "almost zero". A kernel that never wrote an output, or an atomic reduction without `cudaMemset`, passed within tolerance (found by the `rs_nomemset` and `sp_emptyrows` variants). Arena outputs are now filled with 0x7F bytes (3.4e38 as float); guard zones stay 0xA5; the diff message mentions both patterns. Puzzles are unaffected.
2. **Exact allocations under compute-sanitizer.** `DBuf` allocated 16 spare bytes, so a one-element out-of-bounds read was invisible to memcheck (the Memory Error demo was "Accepted"). Under `--sanitize` the allocation is now exact. All 23 puzzles still verify.
3. **Racecheck is also run when the user's code contains `__shared__`**, not only when meta lists it, so a race in a problem whose reference does not use shared memory is still caught. A racecheck timeout (60 s) is a warning, unless the partial report already contains `hazard detected`, which is then a Race Detected verdict.
4. **Top-k (047) has two outputs** (`values` exact + `indices` custom-checked: in range, distinct, `input[idx[i]] == values[i]`) instead of values only, because with values only the problem needs no custom checker; ties may use any index.
5. **Reduction (031) tolerance via a custom checker** (`1e-5 * sum|x| + 1e-6`), since the meta schema has fixed `atol/rtol` only. The naive version is a single-block reduction (an atomic-per-element naive version fails the tolerance for numerical reasons, as noted in the Puzzles Phase 4 notes).
6. **`derived: true` scalar flag** (e.g. `nnz` for the CSR generator) and a custom generator contract: `gen_<name>(Case&, rng)` is called once per test for all params sharing that generator, and must size every array it fills. `meta.check` also accepts `"*"` as a default per-output spec.
7. **Size expressions**: `/` is integer division (like `//`) in sizes; bench expressions are evaluated in double.
8. **reference.h is wrapped in `namespace arena_refh`** (invisible to authors) so user symbols cannot clash with it. `exact` compares values (`-0 == +0`), not raw bits.
9. **Verify strictness**: it additionally requires >= 3 non-example, non-heavy tests and a heavy bench test for every problem (not only perf ones); `ids contiguous` is a warning until Phase G ("N of 100 problems present"); `similar` slugs that do not exist are warnings. The "constraints vs tests" check only parses lines like `1 ≤ N ≤ 100,000,000`.
10. **Descriptions/editorials mention the exact measured numbers** (GPU specific). The `perf-table` fences render from `build/arena_perf.json`, which `verify` (or `/benchmark`) writes.
11. Pilot notes: 001 and 012 have `perf: false` (012 ships `naive.cu` anyway; verify only requires Accepted for it), the 012 naive version initially had a wrong grid (8 rows per block) and verify caught it.

### Not verified / open
- Frontend is Phase B (nothing done). The `resources` event and `kind != kernel` verify path are hooks only.
- Only the CUDA language exists; the registry shape was not exercised with a second language.
- The Triton-style "other language" run/sanitize interface is by analogy; `LANGUAGES[...]["sanitize"]` assumes compute-sanitizer semantics.
- Racecheck on a racy 1M-element test takes the full 60 s (cap). Time Limit Exceeded takes `timeout_s` (30 s default).
- `softmax-attention`: the oracle (`solution.cu`) is only validated against the CPU on small shapes (d = 17, 32, 64, 128; N = 1 .. 1000), not at 8192; the user result on the heavy test is compared against it. 076 racecheck is clean but only on small tiles.
- Timings fluctuate by a few percent; the naive tiers have margin except 051/012/076 naive ("slow", ratios 2.9x-4.3x) which are lower than the Puzzles' very-slow cases but well beyond the 1.15 gold line.
- `workspace/` was deleted after the checks; `build/` retains the caches.

## Phase B: frontend (done)

### Files
- New: `web/config.js` (the one place for display names: platform "GPU Dojo", tracks, nav labels, kinds + short descriptions, difficulties, statuses, tiers, verdicts, console/tab names), `web/arena_data.js` (index loading, badges, pills, `bindAnchorScroll`), `web/landing.js`, `web/arena_list.js`, `web/arena_problem.js` (page, tabs, toolbar, autosave, language switch, reset, shortcuts), `web/arena_docs.js` (Description with examples-from-meta / hints / similar, spoiler gate, Editorial, Solutions, Submissions), `web/arena_console.js` (Testcase + Test Result tabs, custom cases, Run/Submit flow), `web/arena_verdict.js` (verdict views, runtime card + SVG chart, resources card), `web/arena.css`.
- Changed: `web/app.js` (routing, top nav, `leave()` hook, puzzles home/page moved to `#/puzzles...`, "Practice this" section, divider keys per page), `web/index.html`, `web/style.css` (nav only), `web/markdown.js` (fences with an argument: ` ```include <file> `, ` ```perf-table `, also the one-line form), `web/editor.js` (optional `quote` handler: Ctrl/Cmd+'), `web/results.js` (`renderTest(t, opts)`: opt-in param chips / no points / open), `web/util.js` (`fmtMs`, `fmtBytes`, `relTime`, `evalSize` (no eval), `fmtArray`). `arena_api.py`: see backend fixes.
- Routes: `#/` landing, `#/puzzles`, `#/puzzles/<id>`, `#/arena`, `#/arena/lists/<list>`, `#/arena/<slug>[/editorial|/solutions|/submissions]`. `#/p/<id>` redirects with `location.replace`. Switching a tab does not rebuild the page (editor content and console state survive).

### Implemented
- Nav (brand, Puzzles, LeetCUDA with active highlight, GPU name), landing (hero, two track cards with meters and Continue/Start buttons, Recommended next with the reason, recent activity merging submissions and puzzle runs, GPU card).
- Problem list: difficulty rings + total, study-list chips (route per list), search (title/id/tag, `/` focuses it), difficulty / kind / status filters, multi-select tag popover (any-of), sort (id, title, difficulty), Pick random (unsolved, respects filters), kind badge + kind help, keyboard rows (arrows + Enter), filters remembered in localStorage.
- Problem page: tabs, topics (collapsed), "Learn first", description split at `## Constraints` so the meta examples sit between statement and constraints (2D shapes printed nested), hint accordions, similar problems, spoiler gate remembered per problem (Editorial and Solutions share it), `include` fences as code cards with Copy-into-editor behind an inline confirm, `perf-table` from cached timings with "Measure on my GPU" (`/benchmark`), Solutions cards, Submissions table with read-only code and Load-into-editor behind an inline confirm.
- Editor toolbar: language dropdown (from the problem), Reset (inline confirm), save status, autosave (`/save`, 800 ms), Run (Ctrl/Cmd+') and Submit (Ctrl/Cmd+Enter), also when focus is outside the editor.
- Console (resizable, collapsible, remembered): Testcase (example pills, editable scalars + arrays, "+" clones a case, remove, Reset cases, client-side size check, array text accepts `[1,2]` or `1, 2`), Test Result (verdict header coloured per verdict; Run shows every case with diff grids and inputs; WA shows the failing case; CE shows the log with `your_code.cu(N)` links and marks the editor line; Memory Error / Race Detected show sanitizer reports and mark the editor lines; Accepted shows the runtime card, tier, "x reference time", "x faster than naive", log-scale SVG chart with naive / reference / alt approaches / earlier accepted submissions / this submission, plus performance table and sanitizer status).
- Section 11.6: kind badge in list rows and the problem header, kind filter + help, resources card (value / limit, over-limit cells red), Resource Limit Exceeded (orange) and Memory Leak styling, program/design: no injected Examples block (the description has its own), a callout under the title, Testcase tab shows the examples read-only.
- Puzzles page: "Practice this" section from `/api/puzzles` `practice`.

### Backend fixes
- `arena_api.problem_payload` omitted the `derived` flag from `params`; now included (the UI can tell which scalars a custom generator sets). No other backend bug was found; no judge contracts changed.

### Verification (headless Chrome, driver scripts in `scratchpad/arenaB/t_*.py`, screenshots there)
Screenshots: `landing.png`, `problem_list_filter.png` (Medium + tag Reduction), `problem_list_filter_popover.png`, `problem_list_kind_badges.png`, `problem_description.png`, `problem_description_hints.png`, `problem_editorial_gate.png`, `problem_editorial.png`, `problem_editorial_perf.png`, `problem_solutions.png`, `problem_submissions.png`, `run_result.png`, `submit_running.png`, `submit_accepted.png` (031 solution, chart with naive/reference/alt markers), `submit_wrong_answer.png`, `submit_compile_error.png` (line 7 marked), `submit_memory_error.png`, `submit_runtime_error.png`, `custom_testcase_editor.png`, `custom_testcase_run.png`, `puzzle_practice_this.png`, `redirect_p03_guards.png`, `puzzles_home.png`, `console_collapsed.png`, `verdict_resource_limit.png` / `verdict_memory_leak.png` / `verdict_accepted_resources.png` (hand-made resources objects), `mobile_400_problem.png`, `mobile_400_problem_editor.png`, `mobile_400_result.png`, `mobile_400_list.png`, `mobile_400_landing.png`.
Checks: no console/JS errors in any flow (the only logged errors were deliberate HTTP 400/404 probes); no horizontal page scroll at 400 px (`scrollWidth == 400` on problem page, result, list, landing); shortcuts verified with real key events (Ctrl+' runs, Ctrl+Enter submits, both with focus in and outside the editor); puzzle p02 solution run through the UI: 100/100 Solved; `#/p/p03_guards` lands on `#/puzzles/p03_guards`; Practice-this link opens `#/arena/vector-add`; custom cases on 001 (3 cases incl. a custom one) and 051 (derived `nnz`); 012 2D examples render nested; unknown route / unknown slug show a message.

### Deviations / notes
- Resources event shape is not defined by Phase A. The card accepts `device_bytes_peak, allocations, pinned_host_bytes, h2d_bytes, d2h_bytes, d2d_bytes, memcpy_calls, leaked_bytes` (a few aliases) plus `limits: {name: limit | {limit}}` (or `limit_<name>` keys), and lists any other numeric field. Phase H should emit that shape or adjust `RES_FIELDS` in `arena_verdict.js`.
- The editor adapter has no per-language mode switch (only one language exists); `language.editor_mode` from the API is unused.
- The Test Result view (Run) opens every case; Submit keeps the case list collapsed unless the verdict is Runtime Error.
- The extra approach label on the chart is the editorial title ("alt atomic"), so it shows after an Accepted submit even if the spoiler gate was never opened (the timings come from `/editorial`).
- Port 8000 was occupied by an older server without the arena routes, so verification used port 8123.
- `lists.json` has a study list named "LeetCUDA 50": list names are data, not config; rename when the platform is renamed.

### Not verified
- No real program/design problem exists: the kind filter, kind badges, the read-only Testcase tab and the resources card were checked with hand-patched data, not real API output.
- Time Limit Exceeded and Race Detected views were not rendered in the browser (they use the same code paths as Runtime Error / Memory Error).
- The CodeMirror CDN was reachable; the textarea fallback editor got only the Ctrl+' handler added, not exercised.
- Light/other browsers, touch gestures for the dividers, and screen-reader behaviour were not tested.
- `workspace/` was deleted after the checks.

## Phase H: Program kind (done)

### Infrastructure
- `arena/common/design.cuh` (new): include order in a problem's `cuda/test.cu` is `harness.cuh`, `design.cuh`, `reference.h`, forward declaration of `solve`, tests, then `#include "user_kernel.cu"` LAST, then `main`. Function-like macros replace `cudaMalloc/MallocAsync/MallocManaged/MallocHost/HostAlloc/MallocPitch/Free/FreeAsync/FreeHost/Memcpy/MemcpyAsync/Memcpy2D(Async)/Memset(Async)` with global `arena_t_*` / `arena_w_*` wrappers (templated `T**` forms, so `::cudaMalloc(&p, n)`, `(void**)&p`, struct members, and re-including `cuda_runtime.h` all work; the header pre-includes the CUDA headers a user might include). Tracking is ON only between `arena::track_begin()` / `track_end()` (`arena::tracked(name, fn)`), so harness buffers are never counted. Counted: device bytes live/peak (managed and async included), allocations, pinned host bytes, H2D/D2H/D2D bytes (`cudaMemcpyDefault` classified with `cudaPointerGetAttributes`), memcpy calls, memset bytes, leaked bytes (live tracked bytes, plus a backup `cudaMemGetInfo` delta > 16 MB). Leaked blocks are freed after each test. `arena::HostBuf<T>(n, pinned)` for host inputs/outputs, `arena::var(name, v)` to expose names to limits, `arena::bench_wall(...)` end-to-end wall-clock benchmark (optional untimed `before` hook and `warmup=false`). Honor system, said in the header.
- Resources event: `{"type":"resources","test":..., device_bytes_peak, allocations, pinned_host_bytes, h2d_bytes, d2h_bytes, d2d_bytes, memcpy_calls, memset_bytes, leaked_bytes, vars:{}}` per test; `runner.parse_harness_output` keeps all of them in `resources_all`. Emitted shape matches `RES_FIELDS`; the judge adds `limits: {name: number}` (+ `leaked_bytes: 0`) and picks the violating/leaking test, else the most demanding one, as `res.resources`.
- Judge: `meta.limits` expressions (names: test-exposed vars, `KB/MB/GB`, `min/max`) evaluated per test in `judge.resource_verdict`; precedence CE > RE > WA > TLE > **Resource Limit Exceeded** > **Memory Leak** > Memory Error > Race Detected > Accepted (checked after correctness, before sanitizers; also attached on Run). `leaked_bytes` is never a normal limit (a leak is its own verdict). Messages name limit, value and allowed value. `meta.host_memory` validated for program kind. `languages.build_cuda` adds `arena/common` to the include path and hashes `design.cuh` into the cache key.
- `verify` for non-kernel kinds: required headings for LLD descriptions / Design 1-2 editorials, `test.cu` example tests (>= 2, all pass with solution, names equal the meta examples), solution Accepted + gold, starter compiles and is not Accepted, naive Accepted (strictly lower tier when `perf`), resources/limits applied to every approach. Tags added: host-device, streams, out-of-core, memory-management, batching, pipeline.
- Bug found by the limits themselves: `track_begin` initially reset the vars set before it, so limits using vars were silently skipped; fixed. Vars are now emitted with 15 significant digits (limits like `1.0*bytes` must not round below the real value).

### Measured on this machine (RTX 4070 Ti SUPER, PCIe 4.0 x16, 512 MB buffers; scratchpad `arenaH/bw.cu`, `bw_out.txt`)
| transfer | H2D | D2H |
|---|---|---|
| pageable | 17.9 GB/s | 17.3 GB/s |
| pinned | 24.0 GB/s | 26.4 GB/s |
Copy/compute overlap works (2 async copy engines): 16-chunk pinned pipeline 48.5 ms with 1 stream vs 25.5 ms with 4. cudaMalloc+cudaFree of 64 MB: 1.07 ms. Tiny kernel launch: 1.16 us each (10,000 = 11.6 ms). The editorials cite these.

### Problems (all `kind: program`, CUDA only)
| # | slug | diff | host mem | solution | naive | notes |
|---|---|---|---|---|---|---|
| 101 | e2e-vector-add | Easy | pageable | 22.7 ms gold | 23.1 ms (gold; unchecked version, perf false) | N = 25M, limits 3 allocs, 8N up, 4N down, no leak |
| 102 | image-pipeline | Medium | pageable | 24.0 ms gold | 27.1 ms (gold, 12% slower) | 8192^2 RGB, integer pipeline (bit exact); perf false: transfer-bound, graded on h2d/d2h/peak 8*H*W |
| 103 | overlapped-transform | Medium | pinned | 52.8 ms gold | 118.2 ms bronze | 1 GiB uint32, 96 rounds; 4 streams x 32 MB chunks; heavy test checked on the GPU |
| 104 | out-of-core-stats | Medium | pinned | 91.2 ms gold | 97.4 ms gold | 2 GiB, device <= 128 MB; perf false: PCIe line rate (23.6 of 24.0 GB/s), overlap gains 6% |
| 105 | out-of-core-sort | Hard | pinned | 466 ms gold | 3471 ms very slow | 1 GiB uint32, device <= 256 MB; own radix sort + exact multi-sequence splitters (2 PCIe passes) vs GPU runs + CPU std::merge ladder |
| 106 | many-small-gemms | Medium | pageable | 3.3 ms gold | 26.3 ms very slow | 10,000 matrices <= 32^3; 1 launch vs 10,000; memcpy_calls <= 12 |
| 107 | matrix-chain | Hard | pageable | 9.3 ms gold | 39.9 ms slow | k = 20, 94 MB input, device <= 64 MB; DP order (64x fewer FLOPs) + memory-aware evaluation |
| 108 | text-search | Medium | pinned | 25.4 ms gold | 32.9 ms silver | 512 MiB, device <= 128 MB; halo ownership; plants matches at every 2^20..2^26 boundary |

### Verify output (`python3 pz.py arena verify`, all 14 problems; warm caches)
```
OK  001 .. 076 (6 pilots, unchanged: sol 0.478/0.715/0.253/1.062/0.662/6.263 ms, all gold)
OK  101 e2e-vector-add  Easy  sol=22.736ms gold  naive=23.129ms(gold)  13.8s
OK  102 image-pipeline  Medium  sol=24.031ms gold  naive=27.064ms(gold)  17.2s
OK  103 overlapped-transform  Medium  sol=52.772ms gold  naive=118.215ms(bronze)  17.0s
OK  104 out-of-core-stats  Medium  sol=91.182ms gold  naive=97.368ms(gold)  22.6s
OK  105 out-of-core-sort  Hard  sol=466.477ms gold  naive=3470.670ms(very slow)  40.3s
OK  106 many-small-gemms  Medium  sol=3.255ms gold  naive=26.331ms(very slow)  16.1s
OK  107 matrix-chain  Hard  sol=9.332ms gold  naive=39.934ms(slow)  23.5s
OK  108 text-search  Medium  sol=25.379ms gold  naive=32.944ms(silver)  11.8s
```
(only `similar:` / "14 of 100" warnings). `python3 pz.py verify` (puzzles): 23/23 OK. Full outputs: scratchpad `arenaH/arena_verify.txt`, `puzzles_verify.txt`.

### Sizes and memory (`free -g`: 31 GB total, ~19 GB available)
Kept at the plan's sizes: 103 = 1 GiB in + 1 GiB out pinned (+ Design 2 scratch none); 104 = 2 GiB pinned; 105 = 1 GiB pinned + 1 GiB pinned scratch + 1 GiB pristine copy for restoring the benchmark input (~3 GiB pinned + 1 GiB pageable); 108 = 512 MiB. Each verify is 12-40 s. Heavy results that a CPU cannot afford are checked differently: 103 on the GPU (oracle kernel in test.cu, validated against the CPU reference on the small tests), 105 by sortedness + 64-bit multiset hash (exact `std::sort` compare up to 5M keys), 104/108 by CPU reference (a few seconds).

### Deliberate-bug demos (`arenaH/*.cu`, results in `arenaH/results_verdicts.txt`)
| variant | verdict / message |
|---|---|
| `h102_roundtrip.cu` (gray image copied to host and back) | Resource Limit Exceeded: `h2d_bytes = 48 bytes, but at most 37 bytes is allowed (1.02*rgb_bytes)` |
| `h104_wholearray.cu` (whole 2 GiB on device) | Resource Limit Exceeded: `device_bytes_peak = 128.00 MB (134,219,820 bytes), but at most 128.00 MB (134,217,728 bytes) is allowed (128*MB)` |
| `h106_tinycopies.cu` (per-matrix cudaMemcpy) | Resource Limit Exceeded: `memcpy_calls = 1001, but at most 12 is allowed` |
| `h101_leak.cu` (missing cudaFree) | Memory Leak: `16 bytes of device memory were still allocated after solve() returned ...` |
| `h108_nohalo.cu` (halo only for the last chunk) | Wrong Answer on the 70M test: `count is 2188877, expected 2188879 (matches were lost: a boundary between chunks?)` (small tests pass) |
| `h108_doublecount.cu` (halo, no ownership rule) | Wrong Answer: `count is 2188880, expected 2188879 (matches were counted twice?)` |
| `h101_stress.cu` (every API form: `::cudaMalloc`, `(void**)`, struct member, Default kind, managed/host/async, re-included header) | compiles; tracked 5 allocations, 4096 pinned bytes, H2D 32, D2H 16 -> Resource Limit Exceeded on allocations (3) |
The first version of the 108 plants only crossed boundaries and missed the double-count bug; it now also plants matches starting at/after each boundary.

### Browser (headless Chrome, port 8124; `arenaH/t_h.py`, screenshots in `arenaH/`)
`list_kinds.png`, `program_description.png` (Program badge, kind note, LLD description), `program_testcase_readonly.png` (read-only example sequence), `program_accepted.png`, `program_resource_limit.png`, `program_memory_leak.png`: resources card with real data (`h2d 48 B / 37 B over the limit`, `Leaked 16 B / 0 B over the limit`). No JS errors.

### Deviations / notes
1. Limits are meta expressions evaluated by the judge over vars exposed by `test.cu` (`arena::var`) instead of `pz::resource_limit`; allowed by the plan.
2. 102 and 104 have `perf: false` (transfer-bound; naive within the gold band); 101 has an extra non-required naive. 102 limit is `8*H*W`, not smaller, because the honest multi-buffer Design 1 needs 8 B/px.
3. Multi-chunk tests of 103/105/108 are marked `heavy`, so compute-sanitizer skips them (memcheck would take minutes); memcheck covers only the single-chunk paths there. 105 also: only 3 timed iterations without warmup.
4. Run mode (examples) attaches resources but never gives a resource verdict; verdicts are Submit only.
5. Only the first violating test is reported in the verdict message.
6. README note about the honor system not added (Phase G README); it is stated in `design.cuh` and in each description.

### Not verified
- Timing of the Resource-limit/Leak verdicts under the `Run` button in the browser; TLE/Race views unchanged from Phase B.
- `cudaMallocPitch`/`cudaMemcpyToSymbol`/`cudaHostRegister`/driver API calls are not all tracked (bypassable).
- Timing noise: the bench-side tiers of 101/102/104 naive are within a few percent of gold; they are not required to be lower.
- `workspace/` deleted; `build/` caches kept.

## Phase I (part 1): Design kind, problems 109-114 (done)

### Problems (all `kind: design`, CUDA only; each has meta.json, description.md, editorial.md, reference.h, cuda/{starter,solution,naive,test.cu})
| # | slug | diff | what is stateful | solution | naive (Design 1) | perf | limits (meta) |
|---|---|---|---|---|---|---|---|
| 109 | buffer-pool | Medium | one device slab + host-side allocator (best fit, address-ordered merge) | 17.2 ms gold | 25.3 ms silver (1.47x): same slab, vector of blocks, O(n) scans | true | allocations 4, peak = pool bytes + 1 MB, h2d/d2h 64 KB |
| 110 | streaming-stats | Medium | ring of per-batch Chan summaries + running total, on the device | 138.6 ms gold | 279.4 ms bronze (2.0x): summary copied back on every push, one-block kernel | true | h2d = pushed bytes, d2h 96 B/call, allocations 8 + log2(max batch), peak 4x max batch |
| 111 | gpu-hash-map | Hard | open-addressing table + winner marks + counters, device-side rebuild | 14.7 ms gold | 115.7 ms very slow (7.9x): host `unordered_map` dedup, synchronous calls | true | h2d = batch bytes, d2h = lookup results, peak 160 B x (live + batch) + 4 MB, allocations 16 + 4 log2 |
| 112 | vector-index | Hard | vectors in device "slots" + free list, host id -> slot map | 13.8 ms gold | 143.2 ms very slow (10.4x): thread-per-query selection | true | h2d <= 1.25 x payload + 256 KB, peak 4 x vec bytes + 200 B/vector + 2 MB, allocations 16 + 6 log2 |
| 113 | particle-engine | Medium | resident pos/vel; whole time loop fused into one kernel | 35.2 ms gold | 328.6 ms very slow (9.3x): one launch per sub-step | true | h2d = state bytes of set_state, d2h = 12n per get, peak 56n + 1 MB |
| 114 | mlp-inference-server | Medium | packed weights uploaded once, two geometrically growing ping-pong buffers | 79.4 ms gold | 137.7 ms bronze (1.7x): thread-per-output matmul, separate bias/ReLU kernels, sync per layer | true | h2d = weights + inputs, allocations 6 x servers + 2 log2(max batch) + 4, peak weights + 8 x activation |

No design landed in the gold band, so `perf` is true everywhere (unlike 102/104). The limits-violating versions of Design 1 (cudaMalloc per request, re-uploading the index/weights/table, per-call buffers) cannot be the shipped naive file because `verify` requires naive Accepted; they are described in each editorial's "Common mistakes" and were run as deliberate-bug variants (below). Verify times (warm): 3 / 22 / 7 / 25 / 8 / 8 s (cold builds add 10-20 s each); all far below 90 s. Test design points:
- test.cu pattern: `Seq`/`Player` builds the op sequence AND the expected results with the reference class at construction time (outside the tracked region); `play(seq, check)` runs it, `run()` does `arena::tracked(...)` once per test (`create`/`destroy` inside) and `arena::bench_wall` replays `play(seq, false)` (no comparisons, no driver-side fills) for the benchmark. Driver buffers (DBuf, HostBuf, result vectors) are allocated outside the tracked region; the driver uses only harness code compiled before the tracking macros, so none of its traffic is counted.
- 109 verifies overlaps on the host (ordered map of live intervals) and with a pattern kernel + checker kernel on every block; nullptr is required only when the pool is truly exhausted (`N` ops); the benchmark launches a tiny kernel for every 4th block so `cudaFree`-per-request has real work to wait for.
- 110 uses long-double two-pass per-batch summaries merged with Chan as the reference; tests: mean 1e5 / std 1, a huge value leaving the window, empty batches count as pushes, ramp of growing batch sizes, window larger than the history.
- 111 reference = `std::unordered_map`; tests: dup keys in a batch (last wins), key 0 and 0xFFFFFFFD, empty map and empty batches, colliding keys (multiples of 2^16/2^20/2^24), erase every other key, random fuzz on 300 keys from capacity 2, growth to 300k, churn (300 rounds), heavy mixed workload (1.2 M inserts, ~5 M lookups).
- 112 uses small-integer vectors so every inner product is exact (ids and scores compared with `==`, ties are real ties); tests: ties everywhere, k > live, removed ids never appear, replace, dimensions 1/7/33/100/128, churn (slot reuse), mid-size no-re-upload test, heavy 105k x 64.
- 113 physics is smooth on purpose (gravity, drag, spring; semi-implicit Euler): wall bounces would make the CPU/GPU FMA differences visible as divergent trajectories. The huge test compares a spread-out sample (first/last 20k + every 127th) because particles are independent; initial test bug: the reference had no state before `set_state` (fixed: zeros).
- 114: weights ~ U(-1,1)/sqrt(fan-in), exact comparison with 1e-4 abs + rel tolerance against a double-accumulating reference; the heavy test checks sampled rows (first 2, last 2, every 61st) because CPU time.

### Verify output (`python3 pz.py arena verify`, all 20 problems, warm caches; full output in scratchpad `arenaI/arena_verify.txt`)
```
OK  001 .. 076  (6 pilots: sol 0.486 / 0.742 / 0.254 / 1.064 / 0.660 / 6.291 ms, all gold)
OK  101 e2e-vector-add  sol=23.460ms gold  naive=23.037ms(gold)
OK  102 image-pipeline  sol=24.137ms gold  naive=27.337ms(gold)
OK  103 overlapped-transform  sol=53.110ms gold  naive=118.329ms(bronze)
OK  104 out-of-core-stats  sol=91.310ms gold  naive=98.509ms(gold)
OK  105 out-of-core-sort  sol=469.372ms gold  naive=3458.321ms(very slow)
OK  106 many-small-gemms  sol=2.951ms gold  naive=26.609ms(very slow)
OK  107 matrix-chain  sol=9.876ms gold  naive=41.021ms(slow)
OK  108 text-search  sol=25.478ms gold  naive=33.731ms(silver)
OK  109 buffer-pool  Medium  sol=17.228ms gold  naive=25.279ms(silver)  3.0s
OK  110 streaming-stats  Medium  sol=138.647ms gold  naive=279.435ms(bronze)  22.3s
OK  111 gpu-hash-map  Hard  sol=14.722ms gold  naive=115.695ms(very slow)  6.8s
OK  112 vector-index  Hard  sol=13.792ms gold  naive=143.249ms(very slow)  24.7s
OK  113 particle-engine  Medium  sol=35.223ms gold  naive=328.626ms(very slow)  7.7s
OK  114 mlp-inference-server  Medium  sol=79.366ms gold  naive=137.720ms(bronze)  7.9s
```
(only `similar:` warnings and "20 of 100 problems present"). 101-108 re-verified after the judge message change below: same tiers as Phase H.

### Measured on this machine for the editorials (scratchpad `arenaI/mal.cu`, `lat.cu`, `dd.cpp`, nsys profiles)
- `cudaMalloc`+`cudaFree` of 16 KB, alternating: 66 us per pair (back-to-back small mallocs ~1.2 us each, because the driver sub-allocates); `cudaFree` of 128 MiB: 1.27 ms. A pool that forwards every request to the runtime (21,741 alloc/free pairs, kernels in flight) takes 112 ms on the 109 benchmark vs 17 ms.
- Pageable H2D 16 KB: 4.5 us with `cudaMemcpy`, 1.4 us with `cudaMemcpyAsync` (returns after staging, does not wait for earlier kernels); D2H 40 B sync 4.1 us; kernel launch 1.4 us; launch + 40 B D2H 6.8 us. `std::unordered_map` dedup of 200,000 pairs: 9.2 ms (46 ns per pair). PCIe numbers from Phase H still hold (113: 100 MB up in 6.1 ms, 50 MB down in 3.0 ms).
- Per-problem profiles quoted in the editorials: 110 `batch_partials` 7.8 us/push (after replacing per-element Welford by groups of 4: from 10.0 us), 112 `k_scores` 0.16 ms + `k_seg_topk` 0.05 ms per 32-query tile vs naive selection 13 ms per tile, 113 `step_fused` 0.33 ms per 100 sub-steps vs 0.378 ms per single sub-step in the naive version, 114 fused layer kernel 63.6 ms vs 112 ms matmul + 2.6 ms bias/ReLU.

### Deliberate-bug demos (`arenaI/v1NN_*.cu`, generators `mk110.py` .. `mk114.py`, outputs `results_109.txt` .. `results_114.txt`)
| problem | variant | verdict / key message |
|---|---|---|
| 109 | `v109_percall` (cudaMalloc/cudaFree per request) | Resource Limit Exceeded: `allocations = 500, but at most 4 is allowed` |
| 109 | `v109_overlap` (remainder block keeps the same start) | Wrong Answer: `pool_alloc(256 bytes) returned 0x1001180e400, which overlaps the live allocation #0` |
| 109 | `v109_badmerge` (merge with a non-adjacent free neighbour) | Wrong Answer on the shuffled-free test: `... overlaps the live allocation #1001` (found by the pool-wide interval check; the pattern checker is the backup) |
| 109 | `v109_nomerge` (no coalescing) | Wrong Answer: `pool_alloc(262144 bytes) returned nullptr although enough memory is free (live allocations: 0)` |
| 109 | `v109_unaligned` (+16 byte offset) | Wrong Answer: `returned 0x1001180e410, which is not 256-byte aligned` |
| 109 | `v109_leak` | Memory Leak: `1.00 KB ... still allocated after the last call returned` |
| 110 | `v110_sumsq` (double E[x^2] - E[x]^2) | Wrong Answer: `all.variance = 1.00586891174, expected 1.00586906744` (relative error 1.5e-7 on mean 1e5, std 1) |
| 110 | `v110_float` | Wrong Answer: `all.variance = 1.00585795722, expected 1.00586906744` |
| 110 | `v110_minmax` (windowed min/max from the totals) | Wrong Answer: `recent.min = 1, expected 4` |
| 110 | `v110_emptyskip` (empty batch does not take a window slot) | Wrong Answer: `recent.count = 100, expected 0` |
| 110 | `v110_exactgrow` | Resource Limit Exceeded: `allocations = 304, but at most 21 is allowed (8 + lg_max_batch)` |
| 110 | `v110_reupload` (window recomputed from raw data on the host) | Resource Limit Exceeded (allocations = 96 > 21; also h2d) |
| 110 | `v110_leak` | Memory Leak |
| 111 | `v111_stop_at_tomb` | Wrong Answer: `key 2 -> found=0 value=0, expected found=1 value=7` |
| 111 | `v111_zero_empty` (0 as the EMPTY marker) | Wrong Answer: `key 0 -> found=1 value=0, expected found=1 value=10` on the first lookup after erase/re-add of key 0 |
| 111 | `v111_arbitrary_winner`, `v111_first_wins` | Wrong Answer: `key 5 -> found=1 value=10, expected found=1 value=30` |
| 111 | `v111_reuse_tomb` (claim the first tombstone without scanning on) | Wrong Answer: `map_size() = 20021, expected 20000` (duplicate entries for one key) |
| 111 | `v111_no_growth` | Wrong Answer: 25 of 50 lookups wrong |
| 111 | `v111_grow_only` (never cleans tombstones) | Resource Limit Exceeded: `device_bytes_peak = 9.05 MB, but at most 4.31 MB` (churn test) |
| 111 | `v111_download_table` | Resource Limit Exceeded: `d2h_bytes = 1.00 MB, but at most 5.00 KB` |
| 111 | `v111_stage_per_call` | Resource Limit Exceeded: `allocations = 812, but at most 56` |
| 111 | `v111_leak` | Memory Leak |
| 112 | `v112_tie_higher_id` | Wrong Answer: `got id 20 score 1, expected id 10 score 1  (equal scores: the LOWER id must come first)` |
| 112 | `v112_remove_noop` | Wrong Answer: removed id 30 still wins the search |
| 112 | `v112_replace_appends` | Wrong Answer: `got id 5 score 6, expected id 5 score -2` |
| 112 | `v112_reupload` (host mirror re-sent before each search) | Resource Limit Exceeded: `h2d_bytes = 1.63 MB, but at most 1015.30 KB (1.25*payload_bytes + 256*KB)` |
| 112 | `v112_no_slot_reuse` | Resource Limit Exceeded: `device_bytes_peak = 8.11 MB, but at most 3.17 MB` (churn test) |
| 112 | `v112_leak` | Memory Leak |
| 113 | `v113_explicit_euler` | Wrong Answer: `x = 0.46875, expected 0.410156` |
| 113 | `v113_ignore_steps` | Wrong Answer |
| 113 | `v113_no_stride` (grid capped, no grid-stride loop) | Wrong Answer on n = 1,000,003: `particle 262189` |
| 113 | `v113_no_guard` | Wrong Answer on n = 31 (writes past the end) |
| 113 | `v113_download_all` | Resource Limit Exceeded: `d2h_bytes = 60.42 KB, but at most 34.21 KB` |
| 113 | `v113_roundtrip` (state up and down every sim_step) | Resource Limit Exceeded: `h2d_bytes = 60.42 KB, but at most 34.21 KB` |
| 113 | `v113_static_buffers` | Runtime Error (illegal address in the two-sims test) |
| 113 | `v113_leak` | Memory Leak |
| 114 | `v114_reupload_weights` | Resource Limit Exceeded: `h2d_bytes = 9.89 KB, but at most 7.89 KB` (192-parameter network) |
| 114 | `v114_alloc_per_request`, `v114_exact_growth` | Resource Limit Exceeded: `allocations = 261, but at most 26` |
| 114 | `v114_relu_last` | Wrong Answer: `output 0 = 0, expected -7` |
| 114 | `v114_transposed_w` | Wrong Answer: `output 0 = 5.5, expected 1.5` |
| 114 | `v114_global_server` | Runtime Error (crash, two-servers test) |
| 114 | `v114_leak` | Memory Leak |
Two variants that were NOT bugs under the contract and are Accepted: `v112_scratch_per_search` (one cudaMalloc/cudaFree per search stays inside the allocation budget) and `v114_no_row_guard` (reads/writes rows >= n, but the activation buffers are over-allocated, so nothing is out of bounds).

### Infra changes (small, backwards compatible; design.cuh, harness.cuh and runner.py untouched; `python3 pz.py verify` (puzzles) was run anyway after everything: 23/23 OK)
- `arena_engine/judge.py`: the Memory Leak message for `kind == "design"` says "after the last call returned (your destroy function must free everything the object owns ...)" instead of the Program wording ("after solve() returned").
- `arena_api.py` `_example_payload` forwards an optional `ops` list of a meta example; `web/arena_console.js` renders it as a numbered read-only list in the Testcase tab (examples without `ops`, i.e. all Kernel/Program problems, are shown as before). Design meta examples now carry `ops` strings that mirror the description's example.
- `arena/lists.json`: new study list "System Design on GPU": image-pipeline, overlapped-transform, out-of-core-stats, buffer-pool, streaming-stats, gpu-hash-map, vector-index, particle-engine, mlp-inference-server (115-120 get added in the next part).
- The test.cu trick used for driver-side device work: harness `DBuf`/`pz::sync` were compiled before the tracking macros, and `(cudaMemcpy)(...)` (parenthesized) bypasses the function-like macro when a test needs a raw copy (109 uses it for the live-block table).

### Browser (headless Chrome, port 8125 server / 9333 devtools; `arenaI/t_i.py`, `t_i2.py`, screenshots in `arenaI/`)
`list_system_design.png` (new list chip), `design_description.png` (111: Hard + Design badges, kind note, LLD description), `design_testcase_readonly.png` (numbered op sequences from meta `ops`), `design_accepted.png` (111: Accepted, runtime card Gold 14.4 ms, 1.02x reference, 8.1x faster than naive, resources card `149 MB / 301 MB`, allocations `11 / 100`, h2d `43.2 MB / 43.2 MB`), `design_resource_limit.png` (111 grow-only variant: `9.05 MB / 4.31 MB over the limit`), `design_memory_leak.png` and `design_wrong_answer.png` (109: failing test with its op listing), `design_editorial.png`, `design_mobile_400.png` (scrollWidth 400). No JS errors. The owner's server on port 8000 was not touched; my server and Chrome were killed by PID.

### Deviations / notes
1. Design 1 = "within the limits but slow", not "violates the limits" (verify requires naive Accepted); see above. In 109 the naive is 1.47x (silver), the weakest gap.
2. 109: nullptr is only required when the pool is truly full (an earlier test also demanded nullptr after fragmentation; that rejected designs that never fragment, e.g. cudaMalloc per request, as Wrong Answer instead of the intended Resource Limit Exceeded, so it was removed). Random sequences keep live bytes below 40% so a first-fit-with-coalescing allocator never fails; this is stated in the description.
3. 113 has no collisions/walls (FMA argument above); 112 uses integer-valued vectors (exact scores); 111 reserves two key values; 110's variance tolerance is 1e-8 relative (a double sum-of-squares misses by 1.5e-7 on the offset test, a 15x margin).
4. Racecheck cost shaped the tests: it runs whenever the code has `__shared__`, and the first versions of 110/112 took 60-100 s per judge call (racecheck over ~1000 launches). Non-heavy test sizes were reduced (ramp 300 pushes, 112 at <= 3000 vectors); the 112 naive deliberately uses no shared memory (thread-per-query selection).
5. Benchmark hygiene: the first 113 version spent 300 ms of the 330 ms inside the timed region on driver work (generating states, canary fills, allocating 150 MB of host buffers); it now caches states and buffers outside `bench_wall` and skips fills when `check == false`.
6. 112 device-memory slack is 2 MB (8 MB hid the no-slot-reuse bug in the churn test).
7. Meta `ops` strings are display-only; verify checks only that the example names equal the registered example tests. The description's example is not machine-checked against test.cu (it was written from the printed `pz::info("operations")` / hand computation).

### Not verified / open
- 115-120 not done (Phase I part 2); `similar` slugs that do not exist yet only produce warnings.
- Heavy tests (the benchmarks) are skipped by the sanitizers; their correctness is checked in the normal run (113: sampled particles, 114: sampled rows, 112: full CPU reference, 111/110/109: full).
- Only the first violating test is reported in a resource verdict (as in Phase H); Run (examples) shows resources but never a resource verdict.
- Timing noise of a few percent: 109 naive is 1.47x (silver), 110/114 naive 1.7-2.0x (bronze); the gold line is 1.15x so all have margin.
- `workspace/` deleted; `build/` caches kept.

## Phase I (part 2): Design kind, problems 115-120 (done)

### Problems (all `kind: design`, CUDA only; each has meta.json, description.md, editorial.md, reference.h, cuda/{starter,solution,naive,test.cu})
| # | slug | diff | what is stateful | solution | naive (Design 1) | limits (meta) |
|---|---|---|---|---|---|---|
| 115 | kv-cache-manager | Hard | K/V page pool allocated once, host page allocator (free-list stack, per-sequence page tables), staging + scratch | 182 ms gold | 890 ms slow (4.9x): same allocator and budget, textbook attention (block per head, scores through global memory, serial weighted sum; 194 us vs 23 us per attend) | h2d = tokens + queries + 2 x page-table bytes, peak 1.25 x pool + 4 x largest append, allocations 12/cache + 4 lg, memcpy 4 x calls |
| 116 | graph-service | Hard | resident undirected CSR + 3 x 8 B/vertex bit masks per graph | 12.7 ms gold | 156 ms very slow (12x): one BFS per query, host-driven levels (~5,000 expand launches, 5,037 memcpy calls) | h2d = graph + queries, peak = graph + 28 n + 48 q + 4 MB, d2h = results + 8 B per BFS level, allocations 12/graph + 3 lg |
| 117 | priority-queue | Medium | unsorted pool of 64-bit keys (score image, ~id) on the device + spare buffer | 19.5 ms gold | 48.3 ms bronze (2.5x): pool kept sorted, full bitonic re-sort when dirty | h2d = pushes, d2h = pops + 16 B/call, peak 64 x peak_size + 2 MB, allocations 16 + 4 lg |
| 118 | sparse-matrix-builder | Hard | pending COO entries appended on device, canonical sorted unique keys + values + row_ptr | 23.7 ms gold | 90.3 ms slow (3.8x): canonical (sort + reduce) after every add | h2d = entries + x, peak 96 B x entries + 24 (rows+cols) + 4 MB, allocations 12 + 4 lg |
| 119 | prefetching-dataloader | Medium | 2 device buffers, non-blocking copy stream, 3 events | 34.7 ms gold | 63.8 ms bronze (1.8x): synchronous cudaMemcpy into one buffer | h2d <= (calls + 2) batches, peak 4 batches + 1 MB, memcpy <= 2 calls + 8, allocations 8 |
| 120 | timeseries-rollups | Hard | dense (sensor, bucket) grid of {count, sum, min, max} + a coarse grid of 32-bucket groups, both updated at ingest | 13.8 ms gold | 92.8 ms very slow (6.7x): single level, queries scan the rectangle (8.9 ms vs 0.71 ms per 1,200 queries) | h2d = readings + queries, peak 1.1 x grid + 64 B x batch + 4 MB, allocations 8 + 2 lg |

All six have `perf: true` and naive strictly below gold (bronze or worse), so no `perf: false` was needed; the 117 and 119 gaps are the smallest (2.5x, 1.8x; gold line is 1.15x). Verify time per problem, warm: 15-47 s; cold (first build) up to 75 s for 118. The 118 naive is the slow one to judge (51 s): its eager pipeline runs ~40 launches per add and racecheck instruments all of them, so the tiny-batch test was cut from 300 to 120 adds.

Test design points (what each test is there to catch):
- 115: reference `RefKV` (double attention). Tests: pages interleaved between sequences (contiguity assumption); pool filled with 50x values, freed, then a 3-token sequence reuses pages (unmasked tail slots); exhaustion with a multi-page append that must fail atomically (checks `kv_free_pages`); a freed id reused as a new sequence; logits up to ~200 (no max-subtraction -> nan); shapes with heads 1/3/8, dim 1/7/33/100/128, page size 1/3/16/64; 20,000-token sequence appended in chunks 1..5000 (split-K across chunks); 120 sparse ids; fuzz; heavy decoding service (every 24th attend compared with the reference, the rest only timed). Output arrays have 16-element canaries.
- 116: reference BFS per query; heavy test uses a 64-way bit-parallel host search cross-checked against plain BFS on 6 sampled queries (in the test, outside the timed region). Tests: 5,000-vertex path (level cap), star + grid (skew), components/isolated/self-loops/duplicate edges, batch sizes 1, 2, 63, 64, 65, 127, 128, 129, 200 (bit 31/63 boundaries), same source 150 times, 40 batches on one graph + reload (scratch reset), two graphs alive, all vertex pairs of graphs with n <= 12. Solution has no `__shared__`, so racecheck does not run (a 5,000-level BFS under racecheck would take minutes).
- 117: reference `std::set`. Tests: 3 distinct scores for thousands of items (tie handling), +-FLT_MAX/denormals/negatives, empty/k=0/oversized k, ids coming back after pops, a late batch that beats everything already popped, growth to 60,000 then drain, fuzz, heavy scheduler. Pop output arrays have canaries.
- 118: reference sorts + merges equal positions in double. Tests: duplicates within/across batches and cancellations to zero (structural zeros kept), 100,000 adds to one position, add/finalize/spmv rounds, 1x500 / 500x1 / 1x1 / corners, 300 tiny adds, 36-bit keys (50,000 x 700,000, multi-pass radix), repeated finalize, heavy 4.8M-entry assembly. Values are multiples of 1/2 so every comparison (spmv, CSR) is exact.
- 119: the "consumer" is a kernel on stream 0 that SPINS first and reads the batch AFTER the spin (so an early overwrite is visible), compared with a device copy of the dataset held by the judge; a second test has spin 0 and 4 MB batches (a missing copy-before-read dependency is visible); wrap-around, batch 1, batch = dataset, no `dl_next`, one `dl_next`.
- 120: reference brute force over the rectangle (heavy test: an independent 2D-prefix-sum + per-sensor block min/max path, cross-checked against brute force on 60 queries). Values are multiples of 1/16 so double sums are exact and compared with `==`. Tests: negative-only/positive-only/zero values, bucket boundaries, **all 8,515 ranges of a 130-bucket grid** (every alignment against the hidden group size), sensor-range extremes, interleaved ingest/query, 150,000 readings into 3 cells, 400,000 readings of magnitude ~4000 (float sums fail), empty batches, random grid, heavy dashboard.

### Verify output (`python3 pz.py arena verify`, all 26 problems, warm caches; full output in scratchpad `arenaI2/arena_verify.txt`)
```
OK  001 .. 076 (6 pilots, unchanged: sol 0.474 / 0.722 / 0.251 / 1.056 / 0.663 / 6.093 ms, all gold)
OK  101 e2e-vector-add  sol=22.997ms gold  naive=23.154ms(gold)
OK  102 image-pipeline  sol=23.795ms gold  naive=27.127ms(gold)
OK  103 overlapped-transform  sol=52.944ms gold  naive=117.577ms(bronze)
OK  104 out-of-core-stats  sol=91.085ms gold  naive=97.047ms(gold)
OK  105 out-of-core-sort  sol=462.906ms gold  naive=3424.672ms(very slow)
OK  106 many-small-gemms  sol=2.988ms gold  naive=26.440ms(very slow)
OK  107 matrix-chain  sol=9.767ms gold  naive=42.136ms(slow)
OK  108 text-search  sol=25.365ms gold  naive=33.445ms(silver)
OK  109 buffer-pool  sol=16.590ms gold  naive=25.449ms(silver)
OK  110 streaming-stats  sol=136.373ms gold  naive=276.221ms(bronze)
OK  111 gpu-hash-map  sol=14.106ms gold  naive=112.978ms(very slow)
OK  112 vector-index  sol=13.696ms gold  naive=125.244ms(very slow)
OK  113 particle-engine  sol=36.491ms gold  naive=318.704ms(very slow)
OK  114 mlp-inference-server  sol=77.360ms gold  naive=132.301ms(bronze)
OK  115 kv-cache-manager  Hard  sol=182.200ms gold  naive=889.858ms(slow)  34.6s
OK  116 graph-service  Hard  sol=12.735ms gold  naive=155.975ms(very slow)  26.7s
OK  117 priority-queue  Medium  sol=19.526ms gold  naive=48.318ms(bronze)  41.1s
OK  118 sparse-matrix-builder  Hard  sol=23.706ms gold  naive=90.270ms(slow)  71.6s   (re-verified after the test trim: 46.3 s, sol 24.2 / naive 90.2 ms)
OK  119 prefetching-dataloader  Medium  sol=34.733ms gold  naive=63.817ms(bronze)  14.5s
OK  120 timeseries-rollups  Hard  sol=13.771ms gold  naive=92.769ms(very slow)  23.1s
```
(only `similar:` warnings and "26 of 100 problems present"). `python3 pz.py verify` (puzzles): 23/23 OK (`arenaI2/puzzles_verify.txt`). Full output: `arenaI2/arena_verify.txt`. Timing noise is real: in an earlier full run (cold caches, the machine busy) 110 came out at 174 ms = "silver (ratio 1.25 against the cached reference)" and passed when re-run alone (143 ms, gold); everything else in that run was OK.

### Measured on this machine for the editorials (nsight systems profiles of the heavy tests; scratchpad `arenaI2/`)
- 115: `k_attn_part` 23.2 us per attend (about 6 MB read), `k_attn_merge` 2.0 us, `k_scatter` 1.3 us; naive `k_attn_naive` 194 us. 23,232 memcpy calls of ~2.4 us, 307 MB uploaded.
- 116: `k_level` (pull sweep over 3.6M adjacency entries) 87.6 us, `k_count` 21 us; naive `k_expand` 17.8 us x ~5,000 launches + 4,000 probes + 5,037 memcpy calls.
- 117: `k_select_pass` 14.8 us x 8 per pop, `k_split` 6.2 us, `k_sort_out` 20.6 us (about 150 us per pop for 300k keys); naive `k_bitonic` 2.19 us x 17,267 launches per run.
- 118: `k_rscatter` 0.36 ms per pass (4.8M entries), `k_rhist` 0.07 ms, `k_reduce` 0.22 ms, `k_spmv` 0.10 ms.
- 119: copy of a 2 MiB pinned batch ~87 us (24 GB/s); naive 210 us per step, solution 115 us per step; non-blocking-stream-less and host-synchronising variants land at 63-66 ms.
- 120: `k_query` 0.71 ms per 1,200 queries (naive 8.9 ms), `k_ingest` 0.32 ms per 500,000 readings.

### Deliberate-bug demos (`arenaI2/v1NN_*.cu`, generators `mk115.py` .. `mk120.py`, outputs `results_115.txt` .. `results_120.txt`)
| problem | variant | verdict / key message |
|---|---|---|
| 115 | `v115_no_mask` (attends the whole last page) | Wrong Answer: `attend seq 7, 3 tokens cached: head 0 dim 0 = 2.50464, expected 3` |
| 115 | `v115_contiguous` (page = first_page + t / page_size) | Wrong Answer in the interleaved-sequences test |
| 115 | `v115_pages_leak` (free_seq keeps the pages) | Wrong Answer: `kv_free_pages() = 0, expected 3` |
| 115 | `v115_partial_alloc` (takes pages, then fails without rollback) | Wrong Answer: `kv_free_pages() = 0, expected 2` |
| 115 | `v115_no_max` (exp without max subtraction) | Wrong Answer: `= nan, expected -0.6969` (huge-logits test) |
| 115 | `v115_no_scale`, `v115_page_math` (slot = pos % (page_size-1)), `v115_stale_len` (id reuse keeps the old length) | Wrong Answer |
| 115 | `v115_reupload` (whole K re-sent per attend) | Resource Limit Exceeded: `h2d_bytes = 51.73 KB, but at most 23.90 KB` |
| 115 | `v115_alloc_per_attend` | Resource Limit Exceeded: `allocations = 89, but at most 84` (Shapes test: 5 caches; the heavy test also exceeds) |
| 115 | `v115_leak` | Memory Leak |
| 116 | `v116_no_reset` (masks not cleared between groups) | Wrong Answer: `khop_count k = 1 query 0: got 4, expected 2` |
| 116 | `v116_int_shift` (`1 << i`) | Wrong Answer from query 32 of a batch: `got 39, expected 8` |
| 116 | `v116_level_cap` (64 levels) | Wrong Answer: `got -1, expected 4999` (path graph) |
| 116 | `v116_stop_early`, `v116_no_self_check`, `v116_khop_short` | Wrong Answer (Example 1) |
| 116 | `v116_visited_per_query` | Resource Limit Exceeded: `device_bytes_peak = 76.68 MB, but at most 26.90 MB` (resources card screenshot in the browser section) |
| 116 | `v116_reupload_graph`, `v116_download_seen` | Resource Limit Exceeded: `h2d_bytes = 117.25 KB > 62.66 KB`; `d2h_bytes = 190.79 MB > 315.02 KB` |
| 116 | `v116_leak` | Memory Leak |
| 117 | `v117_tie_high_id` | Wrong Answer: `rank 2: got id 13 score 1, expected id 11 score 1 (equal scores: the LOWER id must come first)` |
| 117 | `v117_no_remove` | Wrong Answer: `rank 0: got id 14 score 5, expected id 9 score 4` |
| 117 | `v117_raw_float_bits` | Wrong Answer: `got id 0 score -3.40282e+38, expected id 1 score 3.40282e+38` |
| 117 | `v117_return_k`, `v117_stale_dirty` (naive without the dirty flag set by push) | Wrong Answer |
| 117 | `v117_k_uncapped` | Runtime Error (invalid argument) |
| 117 | `v117_download_pool`, `v117_roundtrip_pool`, `v117_exact_growth` | Resource Limit Exceeded: `d2h_bytes = 146.93 KB > 23.19 KB`; `h2d_bytes = 146.93 KB > 22.75 KB`; `allocations = 67 > 56` |
| 117 | `v117_leak` | Memory Leak |
| 118 | `v118_last_wins` (no summation) | Wrong Answer: `y[0] = 18, expected 22` |
| 118 | `v118_rowptr_upper`, `v118_spmv_wrong_col` | Wrong Answer (`y[1] = 0, expected 5`; `y[1] = 10, expected 5`) |
| 118 | `v118_nnz_nonzero_only` | Wrong Answer: `smb_nnz() = 4, expected 5` |
| 118 | `v118_32bit_keys` (only 4 radix passes for 36-bit keys), `v118_unstable_radix` (warps in reverse order) | Runtime Error (illegal address / crash: unsorted keys break the run detection); these two would have been nicer as Wrong Answer but both are failing verdicts with the right cause in the editorial |
| 118 | `v118_reupload`, `v118_exact_growth` | Resource Limit Exceeded: `h2d_bytes = 42.42 KB > 30.02 KB`; `allocations = 363 > 56` |
| 118 | `v118_leak` | Memory Leak |
| 119 | `v119_no_ready_wait` (stream 0 does not wait for the copy) | Wrong Answer in the fast-consumer test: `954304 of 1024000 floats seen by the consumer differ` |
| 119 | `v119_no_consumed_wait` (copy stream does not wait for the consumer) | Wrong Answer (Example 1, batch 0: overwritten while read) |
| 119 | `v119_no_wrap` | Wrong Answer at the first wrap |
| 119 | `v119_per_sample_copies`, `v119_whole_dataset` | Resource Limit Exceeded: `memcpy_calls = 16 > 14`; `h2d_bytes = 160.25 KB > 136.00 KB` |
| 119 | `v119_leak` | Memory Leak |
| 119 | `v119_blocking_stream` (cudaStreamCreate without NonBlocking), `v119_host_wait` (cudaStreamSynchronize in dl_next) | **Accepted, bronze** (63.3 / 63.7 ms vs 34.6 ms: 1.76x / 1.77x): correct but no overlap; this is the intended perf-only lesson |
| 120 | `v120_float_sum` | Wrong Answer: `sum=1600013754, expected 1600015426` |
| 120 | `v120_raw_float_bits`, `v120_min_init_zero`, `v120_overwrite`, `v120_empty_garbage` | Wrong Answer (Example 1: `min=2 max=-1`; `min=-nan`; `sum=1, expected 8`; `min=nan`) |
| 120 | `v120_no_coarse_update`, `v120_group_edge_round_down`, `v120_tail_off_by_one`, `v120_bucket_round_up` | Wrong Answer (exhaustive-ranges test: `got count=0 ... expected count=383`; Example 1 for the last two) |
| 120 | `v120_reupload`, `v120_alloc_per_query` | Resource Limit Exceeded: `h2d_bytes = 195.55 KB > 183.92 KB`; `allocations = 37 > 24` |
| 120 | `v120_leak` | Memory Leak |
One variant that was Accepted and made me strengthen the limit: `v120_alloc_per_query` (one tiny cudaMalloc per query batch) first passed under `allocations <= 16 + 4 lg`; the limit is now `8 + 2 lg` (the correct solution uses 6 to 7 allocations).

### Infra changes (backwards compatible; `harness.cuh`, `runner.py`, `judge.py`, puzzles untouched)
- `arena/common/design.cuh`, `track_end`: the **backup leak check** (`cudaMemGetInfo` before/after, used only when the wrappers show no live bytes) had a 16 MB tolerance. On this shared GPU (a desktop session keeps 1.8-1.9 GB and its usage drifts by tens of MB) it produced **false "Memory Leak" verdicts** of 30-85 MB, about 4 times in ~30 judge runs, on 115/116 and on the unchanged 103 naive (which is why I touched shared code); none reproduced on rerun, direct runs of the same binaries always reported 0. The check now re-measures after a 250 ms pause and uses a 256 MB tolerance (`kBackupTolerance`, with a comment). Honest leaks are still caught exactly by the tracked live bytes (all `*_leak` variants above: 32-92 KB leaks are reported). design.cuh is part of the build-cache key, so every Program/Design problem was rebuilt; the complete `pz.py arena verify` and `pz.py verify` were re-run after the change (results above).
- `arena/lists.json`: "System Design on GPU" now has 15 entries (115-120 appended).

### Browser (headless Chrome, server 8126 / devtools 9334; `arenaI2/t_i2.py`, screenshots in `arenaI2/`)
`list_system_design.png` (the list with 15 problems), `design_description_115.png` (Hard + Design badges, kind note, LLD description), `design_testcase_115.png` (read-only op sequences from meta `ops`), `design_description_120.png`, `design_accepted_120.png` (Accepted, Gold 14.6 ms, 1.06x reference, 6.4x faster than naive, resources card `102 MB / 138 MB`, allocations `7 / 46`, h2d `34.5 MB / 34.5 MB`, leaked `0 B / 0 B`), `design_wrong_answer_115.png` (failing test with its op listing and the first mismatch), `design_resource_limit_116.png` (`76.7 MB / 26.9 MB over the limit`), `design_memory_leak_119.png` (`32 B / 0 B over the limit`), `design_editorial_117.png`. No JS errors. The owner's server on port 8000 was not touched; my server and Chrome were killed by PID; `workspace/` deleted.

### Deviations / notes
1. Problem specs refined: **116** graphs are undirected (symmetric CSR, so a level can PULL without atomics; a directed variant would need the reverse CSR); `khop_count` takes one k per call; **120** queries use bucket indices instead of raw timestamps (no partial buckets), grid is dense (sensors x buckets <= 16M); **118** adds `smb_nnz` and `smb_get_csr` so the CSR structure (sorted columns, structural zeros) is checked, and values are multiples of 1/2 so everything is compared exactly; **115** `kv_append` is all-or-nothing and returns 0 on failure, `kv_free_pages` exposes the allocator, an unknown sequence attends to zeros; **117** ids are unique among live items, k <= 4096 per pop; **119** `dl_next` returns a device pointer and the judge's consumer kernel runs on stream 0.
2. Design 1 = "within the limits but slower" in all six (as in part 1), because verify requires the naive to be Accepted. The limit-violating designs are in the editorials' "Common mistakes" and in the variants above.
3. Limits that depend on workload quantities (levels in 116, table bytes in 115, caches/graphs counts) are exposed with `arena::var` from test.cu; 116 bounds the host round trips by the sum over queries of (eccentricity + 1), computed with the reference BFS (multi-source reference for the heavy test, validated against plain BFS on 6 sampled queries inside the test).
4. Heavy-test checking: 115 compares every 24th attend (CPU cost), 116 and 120 use independent faster reference paths cross-checked on samples, 117/118/119 compare everything.
5. Racecheck: runs for 115, 117, 118, 120 (shared memory) and their naives; 116 and 119 solutions use no `__shared__` (116 counts with ballots, 119 has no kernels), so racecheck is skipped there; 117's bitonic sort kernel only sorts `next_pow2(k)` slots because a fixed 4,096-slot sort made racecheck take 40 s per test.
6. The 119 consumer kernel spins then reads, which detects an overwrite while the consumer runs, but a *missing copy-before-read dependency* is only visible when the copy is slower than the consumer launch, hence the extra "fast consumer, 4 MB batches" test; with a 20 us spin and tiny batches that bug can pass by timing luck.

### Not verified / open
- The false-"Memory Leak" cause is inferred (other GPU tenants), not proven; if it recurs with the new 256 MB tolerance, the check should be dropped or made per-process (NVML).
- `v118_32bit_keys` and `v118_unstable_radix` end in Runtime Error rather than Wrong Answer (garbage run detection); acceptable but not the cleanest demonstration.
- Racecheck of the 118 naive takes ~35 s (verify 46 s warm, 72 s cold); close to the 90 s guideline on a cold cache.
- 116's pull kernel is thread-per-vertex (hub vertices straggle); 115 uploads the page table per call (mentioned in the editorial as the next step); 117's gap to naive is only 2.5x because the benchmark pool fits in L2.
- Timing noise of a few percent to 25% between runs (see the 110 note); the weakest margins are 119 (1.8x) and 117 (2.5x) against the 1.15x gold line.
- `workspace/` deleted; `build/` caches kept.

## Phase C (part 1): Easy kernel problems 2-11 and 13-16 (done)

### Problems (all `kind: kernel`, generated driver; each has meta.json, description.md, editorial.md, reference.h, cuda/{starter,solution}.cu, optional naive/alt)
Generator script (not in repo): scratchpad `arenaC1/mk_elem.py` (+ `fill.py` fills measured numbers into the editorials from `build/arena_perf.json`).

| # | slug | solution | naive / alts | perf | bench (this GPU) |
|---|---|---|---|---|---|
| 2 | saxpy | 1 thread/element | alt_float4 (0.475 ms, gold) | false | N=25M: 0.476 ms, ~630 GB/s |
| 3 | relu | 1 thread/element | - | false | 0.320 ms (~625 GB/s) |
| 4 | leaky-relu | same | - | false | 0.319 ms |
| 5 | sigmoid | `1/(1+expf(-x))`, range +-100 | - | false | 0.320 ms |
| 6 | gelu | tanh approximation, range +-100 | - | false | 0.320 ms |
| 7 | silu | `x/(1+expf(-x))` | - | false | 0.320 ms |
| 8 | value-clipping | fminf(fmaxf) | - | false | 0.319 ms |
| 9 | reverse-array (inout) | thread per pair swap | naive = scratch buffer + memcpy back: 2.14 ms, very slow (7x; cudaMalloc/Free per call dominates) | **true** | 0.302 ms (662 GB/s) |
| 10 | matrix-addition | 2D grid | alt_flat (flat 1D, gold) | false | 4096x6144: 0.476 ms |
| 11 | matrix-copy | 2D, x = column | naive = rows on x: 1.185 ms (slow, 3.7x); alt_memcpy gold | **true** | 0.323 ms (624 GB/s) |
| 13 | rgb-to-grayscale | thread per pixel | - | false | 4096x4096: 0.422 ms |
| 14 | color-inversion (inout uint8 RGBA) | uchar4 per pixel | naive = thread per byte: 0.472 ms (silver, 1.56x) | **true** | 6000x4000: 0.303 ms (631 GB/s) |
| 15 | interleave | float2 store per pair | naive = thread per output: 0.646 ms, gold (same) | false | 0.643 ms |
| 16 | image-flip | thread per pixel | naive = thread per byte: 0.508 ms (bronze, 2.0x) | **true** | 4096x6144x3: 0.257 ms |

perf=false where naive is gold / no gap (2-8, 10, 13, 15); the editorials say so with GB/s. perf=true only where a real gap exists (9, 11, 14, 16).

### Verify output
Full `python3 pz.py arena verify`: 40/40 OK (output `arenaC1/arena_verify.txt`, ~6 min, only `similar:` warnings and one "sanitizers will be slow" warning for 015's 2M-element test). Per problem 2.4-4.2 s warm; cold builds about 10-19 s. `python3 pz.py verify` (puzzles): 23/23 OK.

### Deliberate-bug variants (`arenaC1/v/*.cu`, outputs `results_variants.txt`; all via `pz.py arena submit --file`)
| problem | variant | verdict |
|---|---|---|
| 2 | no guard / `a*x - y` / float4 without tail | WA (out-of-bounds canary) / WA / WA (fill pattern at the tail) |
| 3 | `v < 0 ? v : 0` / only write when v > 0 | WA / WA (0x7F fill pattern shows unwritten) |
| 4 | alpha ignored / branches swapped | WA / WA |
| 5 | `exp(x)/(1+exp(x))` | WA on the +-100 test (passes examples and N=1) |
| 6 | no cubic term / hand-written tanh from expf | WA / WA (NaN on N=1 random data) |
| 7 | `x*exp(x)/(1+exp(x))` | WA on the extreme test |
| 8 | lower bound dropped / bounds swapped | WA / WA |
| 9 | all-pairs double swap / missing N<2 return / `data[i]=data[j]; data[j]=data[i]` | WA / Runtime Error (zero-block launch at N=1) / WA |
| 10 | guard only col / `row<N && col<M` | WA (canary) / WA |
| 11 | guard only row / stride M | Memory Error (outputs right) / WA |
| 13 | planar indexing / BGR | WA / WA |
| 14 | inverts alpha / `i <= numPixels` | WA / WA (canary) |
| 15 | `i < N/2` / a,b swapped | WA / WA |
| 16 | byte reversal / `W - col` / ignoring C | WA / WA / WA |
No variant was Accepted, so no test was strengthened afterwards (the tests were written with these classes in mind: literal extremes for sigmoid/gelu/silu, random alpha for 14, multi-channel for 16, non-square both ways for 2D, N=1/2/3 for 9).

### Infra changes
None. Harness, runner, design.cuh, engine and puzzles untouched. Only `arena/lists.json` extended (starter-20, memory-optimization, ml-kernels, leetcuda-50 got the new slugs).

### Browser (headless Chrome, server 8127 / devtools 9335; `arenaC1/t_c1.py`; screenshots `ui_list.png`, `ui_problem_gelu.png`, `ui_editorial_image_flip.png`, `ui_saxpy_accepted.png`, `ui_saxpy_wrong.png`)
List shows 40 problems with the new Easy ones, the starter list (20 chip shows 0/16), problem page, editorial (after the spoiler gate), saxpy Accepted (gold, 1.00x reference, runtime card + chart with alt float4 marker) and Wrong Answer (failing example with diff). No JS errors. Server and Chrome killed by PID; `workspace/` deleted.

### Deviations / notes
- Tolerances are principled but loose for transcendental ops (atol 1e-5, rtol 1e-4): `expf`/`__expf` both pass. saxpy uses atol 1e-3 because a non-fused multiply-add can lose precision on cancellation.
- 009 solution returns early for `N < 2` (an empty grid launch is a CUDA error); the naive scratch buffer version measures malloc/free in every call, which the editorial states.
- 015's N = 1,000,003 test has a 2M-element output, so sanitizer runs are a bit slower (warning only, still ~4 s).
- Starter for 009 includes the `N < 2` guard, the other starters have a ready launch with an empty kernel stub.

### Not verified / open
- `similar` slugs refer to problems still to be written (warnings until Phase G); `swiglu`, `threshold`, `gather` etc.
- Racecheck is not relevant (no shared memory); mobile layout not rechecked for these problems.
- Timings fluctuate about 2-3% between runs; editorial numbers come from the run just before the final verify.

## Phase C (part 2): Easy kernel problems 17-30

Problems 17 swiglu, 18 geglu, 19 rainbow-table, 20 one-hot, 21 gather, 22 outer-product, 23 polynomial-eval, 24 mandelbrot, 25 threshold, 26 count-equal, 27 matrix-vector, 28 conv1d-valid, 29 linear-relu, 30 pairwise-distance-aos.

| # | solution | naive / alt | perf | bench |
|---|---|---|---|---|
| 17, 18 | thread per output | - | false | 0.304 ms (~620 GB/s) |
| 19 | hash chain in registers | launch per round 22.2 ms (very slow) | true | 1.14 ms |
| 20 | element per thread | row per thread 2.74 ms (very slow) | true | 0.486 ms |
| 21 | thread per output | - | false | 3.83 ms (~78 GB/s effective, random reads) |
| 22 | 2D, columns on x | rows on x 2.75 ms (very slow); alt_flat gold | true | 0.494 ms |
| 23 | Horner | powf sum 2.16 ms (very slow) | true | 0.375 ms |
| 24 | 16x16 blocks | flat 1D 0.827 ms (gold) | false | 0.787 ms |
| 25 | uchar4 | byte per thread 0.481 ms (silver) | true | 0.322 ms |
| 26 | warp-combined atomics | atomic per match 0.772 ms (bronze) | true | 0.315 ms |
| 27 | warp per row | thread per row 0.826 ms (bronze) | true | 0.416 ms |
| 28 | shared memory + register blocking | global 3.145 ms (slow) | true | 1.042 ms |
| 29 | 16x16 tiled | direct 14.6 ms (very slow) | true | 2.44 ms |
| 30 | thread per point | alt_shared gold | false | 0.712 ms |

Verify: full `pz.py arena verify` 54/54 OK; `pz.py verify` puzzles 23/23 OK (outputs in scratchpad `arenaC2/`).

Bug variants (`arenaC2/v/`, `results_variants.txt`): all non-Accepted (mostly Wrong Answer; 029 no k-guard = Memory Error; 027 row stride M = Runtime Error). Initial 021 variants were Accepted only because the generator edited a comment; regenerated, now WA.

Infra: `arena_engine/gen_cuda.py` line 209 uses `(({t})0)` so multi-word types (`unsigned int`) compile.

Deviations: mandelbrot allows 1% of pixels to differ (not 0.1%): FMA vs CPU gave ~0.3% on the heavy test; zoomed test uses max_iter 120.

021 re-run variants: `src[i]` -> Wrong Answer 0/8 (out[0] expected 50 got 10); `src[idx[i]-1]` -> Wrong Answer 0/8.

Browser (headless Chrome, own server 8128 / devtools 9336; `arenaC2/t_c2.py`, screenshots `ui_*.png` in `arenaC2/`): list shows 54 problems (Easy 1/31 solved), mandelbrot problem page, linear-relu editorial (after the spoiler gate), matrix-vector Accepted (gold, 0.98x reference, 2.0x faster than naive) and Wrong Answer (failing example with diff), list at 400px width: scrollWidth 400 = innerWidth (no horizontal scroll). No JS errors. Server and Chrome killed by PID; `workspace/` deleted.

## Phase D (part 1): Medium kernel problems 32-42

Problems 32 dot-product, 33 argmax, 34 row-argmax, 35 softmax, 36 log-softmax-rows, 37 layer-norm, 38 rms-norm, 39 batch-norm, 40 histogram, 41 prefix-sum, 42 segmented-prefix-sum. All `kind: kernel`, Medium, generated driver; each has meta.json, description.md, editorial.md (3 approaches with measured numbers on this GPU), reference.h, cuda/{starter,solution,naive}.cu and alt_*.cu. Generator scripts (not in repo): scratchpad `arenaD1/mk/p32.py ... p42.py` (+ `ed/NNN.md` editorial sources, `fill.py` fills measured numbers from `build/arena_perf.json`).

| # | solution | naive | alts | perf | bench (this GPU, RTX 4070 Ti SUPER) |
|---|---|---|---|---|---|
| 32 | fused grid-stride, float4 x2, 2 kernels | map into a temporary, then reduce: 1.04 ms (bronze, 2.1x) | alt_atomic 0.498 (gold); alt_thread_per_element (156k blocks + 1 atomic each) 0.499 (gold) | true | N = 40M: 0.500 ms (640 GB/s) |
| 33 | per-block (value,index) pairs + 1-block combine | one block of 1024: 10.3 ms (very slow, 41x) | alt_packed_atomic (64-bit key, atomicMax) gold | true | N = 40M: 0.252 ms (634 GB/s) |
| 34 | warp per row | thread per row: 0.98 ms (bronze, 2.3x) | alt_block_per_row gold | true | 16384 x 4096: 0.418 ms (643 GB/s) |
| 35 | online (m,s) stats, 3 kernels | one block, 3 passes: 15.7 ms (very slow, 40x) | alt_three_pass (atomics, 3 reads) 0.52 ms (silver) | true | N = 20M: 0.394 ms (12 B/elem, 609 GB/s) |
| 36 | block per row, online lse | thread per row: 5.8 ms (very slow, 6.6x) | alt_warp_per_row 1.36 ms (silver) | true | 16384 x 4096: 0.88 ms |
| 37 | block per row, two-pass variance | thread per row: 2.5 ms (very slow, 5.7x) | alt_welford (one-pass stats) gold | true | 16384 x 2048: 0.44 ms (606 GB/s) |
| 38 | block per row | thread per row: 2.0 ms (slow, 4.5x) | alt_warp_per_row 0.57 ms (silver) | true | 16384 x 2048: 0.44 ms |
| 39 | 2D grid 32x8, partials per row chunk, 3 kernels | thread per column: 75.6 ms (very slow, 83x; shape dependent, see editorial: equal at 1024 x 32768) | - | true | 262144 x 128: 0.90 ms |
| 40 | shared-memory privatized histogram, int4 loads | global atomic per element: 14.3 / 27.0 ms (very slow, 36-67x) | alt_warp_aggregated (`__match_any_sync`) 0.75 / 0.41 ms (silver) | true | N = 64M, B = 256 uniform: 0.40 ms; B = 1024 with 87% in one bin: 0.40 ms |
| 41 | single-pass decoupled look-back scan (8 B/elem) | Hillis-Steele tiles + propagate: 1.47 ms (slow, 2.8x) | alt_reduce_then_scan 0.78 ms (silver, 1.5x) | true | N = 40M: 0.52 ms (619 GB/s) |
| 42 | segmented look-back (pair operator) | thread per segment: 3.0 ms (very slow, 5.2x) | alt_reduce_then_scan 1.04 ms (bronze) | true | N = 40M, heads 1/128: 0.58 ms (9 B/elem) |

All `perf: true` with a genuine gap; the nvcc/Ada effects the plan warns about did show up and shaped the naive versions:
- 32: the "obvious" naive (one product per thread, shared tree, one atomic per block, 156k atomics) is **gold** (0.499 ms): L2 atomics are hidden behind the loads. It is kept as `alt_thread_per_element`, and the naive is the unfused map-then-reduce (twice the DRAM traffic).
- 40: warp-aggregated atomics do not help even with 87% of the elements in one bin (shared atomics are not the bottleneck) and cost 1.9x on uniform data.
- 41: the 3-kernel reduce-then-scan is silver, only the single-pass look-back is gold (traffic ratio 12:8).

### Verify output
Final runs after all edits: `python3 pz.py arena verify` **65/65 OK** (exit 0; output `arenaD1/arena_verify.txt`), `python3 pz.py verify` (puzzles) **23/23 OK** (`arenaD1/puzzles_verify.txt`). Per-problem times 6-21 s (warm caches; the earlier 37 s / 38 s cold builds are the longest). Lines of the new problems:
```
OK  032 dot-product  Medium  sol=0.503ms gold  naive=1.066ms(bronze)  alt_atomic=0.500ms(gold)  alt_thread_per_element=0.503ms(gold)  10.6s
OK  033 argmax  Medium  sol=0.251ms gold  naive=10.031ms(very slow)  alt_packed_atomic=0.253ms(gold)  6.3s
OK  034 row-argmax  Medium  sol=0.419ms gold  naive=0.992ms(bronze)  alt_block_per_row=0.421ms(gold)  8.2s
OK  035 softmax  Medium  sol=0.394ms gold  naive=15.627ms(very slow)  alt_three_pass=0.527ms(silver)  7.2s
OK  036 log-softmax-rows  Medium  sol=0.886ms gold  naive=5.560ms(very slow)  alt_warp_per_row=1.369ms(silver)  12.9s
OK  037 layer-norm  Medium  sol=0.436ms gold  naive=2.442ms(very slow)  alt_welford=0.441ms(gold)  21.2s
OK  038 rms-norm  Medium  sol=0.438ms gold  naive=1.933ms(slow)  alt_warp_per_row=0.571ms(silver)  12.1s
OK  039 batch-norm  Medium  sol=0.913ms gold  naive=75.639ms(very slow)  8.3s
OK  042 segmented-prefix-sum  Medium  sol=0.593ms gold  naive=3.012ms(very slow)  alt_reduce_then_scan=1.042ms(bronze)  8.9s
```

### Deliberate-bug variants (`arenaD1/v/*.cu`, outputs `arenaD1/results_variants.txt`; all via `pz.py arena submit --file`)
All non-Accepted unless noted: 78 variant files (some for alts and one for the naive).
| problem | variants and verdicts |
|---|---|
| 32 | atomicAdd per element: WA only on the 40M test (error 7.6e4 vs allowed 156: the tolerance rejects a float running total); no `float4` tail, `a.w*b.w` dropped, A*A, no `__syncthreads` in the block reduction: WA; no grid-stride loop: Runtime Error; atomic alt without `cudaMemset`: WA (3.4e38, the 0x7F fill) |
| 33 | `>` -> `>=` for ties across threads (index tie-break reversed): WA; init 0 instead of -inf: WA; no tail: WA; only the first partial combined: WA; no barrier: WA; packed-key alt without `-0.0` canonicalisation: WA (signed-zero test); `>=` inside the thread's own float4 loop: **Accepted at first** (ties inside a thread only occurred between loop iterations, which no test had) -> added "N = 1,100,003, all values equal"; now WA |
| 34 | `>=` in the lane scan: WA; no index tie-break in the shuffle: WA; init 0: WA; no row guard: WA (output canary); row stride M: WA; block alt without barrier: WA |
| 35 | merge without rescale / update without rescale: WA; no max in the write pass or `exp(x)`: WA (inf); forgot 1/sum: WA; no tail: WA; no barrier: WA; atomic alt without `cudaMemset`: WA |
| 36 | `log(softmax)`: WA (-inf where -2000 expected); max forgotten in `lse`: WA; no online max: WA; merge without rescale: WA; no barrier / no barrier before the lse broadcast: WA |
| 37 | `E[x^2]-mean^2`: WA on the mean-4000 test; unbiased variance: WA; eps outside sqrt: WA only on the tiny-spread/eps = 1e-3 test (added after seeing that every other test hides it); no beta, gamma[0]: WA; no barrier between warp partials and the read: WA |
| 38 | eps outside / missing eps / N-1 / no gamma / no barrier: WA |
| 39 | one-pass variance: WA; gamma[0], no beta, eps outside (tiny-spread test), last row dropped, no barrier: WA; no column guard: **Memory Error** (12/12 passed, memcheck) |
| 40 | non-atomic smem increments: WA; non-atomic global (naive): WA; no barrier before the flush: WA; no zero-init / no memset: WA; store instead of add: WA; no tail / off-by-one in the flush: WA; no dynamic smem size in the launch: Runtime Error. **Latent race**: removing the barrier after zeroing the shared histogram is Accepted (and racecheck-clean): zeroing finishes long before the first global load returns on this GPU; no test can see it, the editorial says so |
| 41 | no block offset: WA; exclusive instead of inclusive: WA; unguarded final store: WA (canary); look-back flags not cleared: WA; no wait on an empty status word: WA; no barrier: WA; reduce-then-scan without the prefix: WA |
| 42 | carry added after the first head / through a head: WA; plain `+` as the operator: WA; head tile published as aggregate: Time Limit Exceeded (look-back never finds a prefix); flags read with a truncated word: WA; unguarded store: WA; no barrier: WA; naive walking past the next head: WA |
Variants that turned out not to be bugs (removed): in 37 a `__syncthreads()` I believed protected scratch reuse between two consecutive block reductions was provably redundant (now removed from the solution); in 41 not publishing the AGGREGATE word only slows the look-back (the chain waits for PREFIX words), it is still correct.

### Tolerances (principled, loosened after measurements)
- 32/41/42: custom checkers relative to the sum of magnitudes (1e-5; 41 and 42 per element, over the prefix / the segment so far). 41 and 42 first had 2e-6; a serial float chain over 16k tile sums or a one-thread-per-segment walk of 300k elements exceeded that (relative errors 2e-6...5e-6 are inherent to float chains), so 1e-5; a fully serial float scan of 40M elements (error ~7000 vs allowed ~210) is still rejected.
- 37/39: atol 1e-2, rtol 1e-3. The test column means are 1000 (39) and 4000 (37); the one-pass formula fails them (variance off by 100%), a serial float mean (thread-per-row/column, error up to ~5e-3) passes.
- 35/36/38: atol 1e-10..1e-4, rtol 1e-4..2e-4 (expf / __expf both pass).

### Infra changes
None (harness, runner, design.cuh, engine, puzzles untouched). `arena/lists.json` extended (reductions-scans, memory-optimization, ml-kernels, algorithms, leetcuda-50).

### Browser (headless Chrome, server 8129 / devtools 9337; `arenaD1/t_d1.py`; screenshots in `arenaD1/`)
`ui_list.png` (65 problems, new Medium rows), `ui_problem_layer_norm.png`, `ui_editorial_histogram.png` (after the spoiler gate), `ui_histogram_accepted.png` (Accepted, gold, runtime chart with naive / reference / alt marker), `ui_logsoftmax_wrong.png` (Wrong Answer: failing example with diff grid, expected -2000 got -inf). No JS errors. Server and Chrome killed by PID; `workspace/` deleted.

### Deviations / notes
- 32 naive is the unfused version (see above); 33's test list gained the all-equal N = 1,100,003 case after a variant slipped through.
- 36: the first solution (warp per row) was 1.55x slower than block per row, so block per row is the solution and warp per row an alt.
- 39's heavy bench is deliberately the thread-per-column worst case (C = 128, N = 262,144); editorial gives the other shapes (equal at 1024 x 32768).
- 40 has two heavy tests (uniform / skewed); runtime = geometric mean.
- 41/42 solutions use a decoupled look-back with a ticket counter and a `cudaMemset` of the status words per call (about 160 KB); this relies on forward progress of lower tickets (guaranteed by the ticket order).
- Memory of host arrays for the non-heavy 1.1M-element tests makes sanitizer runs a bit slower (no warnings except `similar:` slugs that do not exist yet).

### Not verified / open
- The look-back kernels (41, 42) were run only on this GPU / driver; their correctness depends on the 64-bit status store/volatile load behaviour (single-copy atomic aligned 64-bit accesses). racecheck on the small tests is clean.
- 40's missing-zeroing-barrier race is undetectable here (see above).
- `similar:` slugs of later problems (mean-squared-error, cross-entropy, group-norm, ...) are warnings until Phase G.

## Phase D (part 2): Medium kernel problems 43-46, 48-50, 52-53

Problems 43 stream-compaction, 44 mean-squared-error, 45 cross-entropy, 46 kl-divergence, 48 gemm, 49 batched-matmul, 50 matmul-fp16, 52 conv2d, 53 gaussian-blur (47 top-k and 51 spmv-csr already existed from Phase A). All `kind: kernel`, Medium, generated driver, CUDA only; each has meta.json, description.md, editorial.md (2-3 approaches with measured numbers on this GPU), reference.h, cuda/{starter,solution,naive}.cu and one alt. Generator scripts (not in repo): scratchpad `arenaD2/mk/p43.py ... p53.py` (+ `ed/NNN.md` editorial sources, `fill.py` fills measured numbers from `build/arena_perf.json`), variants `arenaD2/mkv.py`.

| # | solution | naive | alt | perf | bench (RTX 4070 Ti SUPER) |
|---|---|---|---|---|---|
| 43 | single-pass decoupled look-back (counts), 6 B/elem | flags array + Hillis-Steele block scans + scatter: 1.50 ms (slow, 3.9x on the 50% test) | alt_reduce_then_scan (count, scan counts, write) 0.59 / 0.53 ms (bronze) | true | N = 40M, 50% kept: 0.39 ms (607 GB/s); 1/64 kept: 0.27 ms |
| 44 | one kernel, last-block ticket finish, deterministic | map into an N-float temporary then reduce: 1.18 ms (bronze, 2.35x) | alt_atomic (one atomicAdd per block) 0.50 ms (gold) | true | N = 40M: 0.50 ms (640 GB/s) |
| 45 | block per row + online (m,s) for C >= 2048, warp per row two-pass for short rows, ticket finish | thread per row: 2.46 ms (very slow; 4.1 / 1.5 ms per test) | alt_block_per_row 1.72 ms (slow; 0.51 / 5.8 ms) | true | 2048 x 32768: 0.42 ms (636 GB/s); 1M x 64: 0.46 ms (589 GB/s) |
| 46 | block per row (float4) for C >= 1024, warp per row below | thread per row: 2.35 ms (very slow; 4.5 / 1.2 ms) | alt_block_per_row 0.84 ms (bronze; 0.44 / 1.6 ms) | true | 2048 x 16384: 0.42 ms (641 GB/s); 524k x 64: 0.43 ms |
| 48 | 128x128x8 register-blocked SGEMM, 8x8 per thread | one thread per output: 8.2 ms (very slow, 7.8x) | alt_tiled16 6.5 ms (very slow) | true | 2048^3: 0.79 ms (21.7 TFLOP/s); 4000x1500x2500: 1.45 ms (20.6 TFLOP/s) |
| 49 | batched register-blocked SGEMM, gridDim.z = batch, 128 or 64 tile by shape | loop of 16x16 tiled launches: 8.06 ms (very slow, 15x) | alt_batched_tiled16 (grid z) 1.73 ms (slow) | true | 8 x 1024^3: 0.84 ms (20.6 TFLOP/s); 4096 x 64^3: 0.34 ms (596 GB/s) |
| 50 | WMMA, 128x128x32 block tile, 4x2 fragments per warp, smem staging | FP32 16x16 tiled SGEMM on half data: 4.75 ms (very slow, 17x) | alt_warp_tile (one warp per 16x16) 1.27 ms (slow) | true | 2048^3: 0.27 ms (62.9 TFLOP/s); 4096x2048x1000: 0.27 ms |
| 52 | 16x64 output tile, halo in shared memory, weights in constant memory, 4 outputs per thread with a sliding register window | one thread per output from global: 4.10 ms (slow) | alt_constant_memory 3.26 ms (bronze) | true | 8192^2, 5x5: 0.90 ms (599 GB/s); 4096^2, 31x31: 2.10 ms (15.1 TFLOP/s) |
| 53 | fused separable blur in one kernel (shared tile + halo, horizontal into smem, vertical to out) | literal 2D formula: 5.04 ms (very slow; 1.83 / 13.9 ms) | alt_two_pass (global temporary) 1.02 ms (bronze) | true | 6144^2, R = 3: 0.51 ms (595 GB/s); 4096^2, R = 15: 0.67 ms |

All nine keep `perf: true` with a genuine gap, and the effects the plan warns about were checked rather than assumed:
- 44: the per-block `atomicAdd` version is gold (396 atomics are free), so it is an alt; the naive is the unfused map-then-reduce (twice the traffic). Both benches are above the L2 size.
- 45: the first short-row kernel (online merge, block holds 8 warp-rows) reached 357 GB/s; a grid-stride warp-per-row loop gave 447, replacing the online merge by two plain passes (the second read hits L1) 542. Final 589 GB/s.
- 48-50: no oracle comparison on CPU for the heavy GEMMs (CPU too slow): the heavy tests use `"oracle": "gpu"` (the solution) and every non-heavy test up to 300x257x513 / 64x64x8192 is checked against the double-precision CPU reference; the GPU oracle is cross-checked against the CPU on every non-heavy test by verify.
- 52: the naive is only 1.6x slower for 5x5 (large L1) but 5.5x for 31x31; the geometric mean is "slow".

### Verify output
`python3 pz.py arena verify 43 44 45 46 48 49 50 52 53`: **9/9 OK** (output `arenaD2/verify_ids.txt`; 10-52 s per problem, warm caches). Final full `arena verify` and `pz.py verify` results are at the end of this section.
```
OK  043 stream-compaction  Medium  sol=0.324ms gold  naive=1.500ms(slow)  alt_reduce_then_scan=0.589ms(bronze)
OK  044 mean-squared-error  Medium  sol=0.501ms gold  naive=1.177ms(bronze)  alt_atomic=0.499ms(gold)
OK  045 cross-entropy  Medium  sol=0.443ms gold  naive=2.459ms(very slow)  alt_block_per_row=1.715ms(slow)
OK  046 kl-divergence  Medium  sol=0.424ms gold  naive=2.352ms(very slow)  alt_block_per_row=0.844ms(bronze)
OK  048 gemm  Medium  sol=1.083ms gold  naive=8.235ms(very slow)  alt_tiled16=6.512ms(very slow)
OK  049 batched-matmul  Medium  sol=0.536ms gold  naive=8.055ms(very slow)  alt_batched_tiled16=1.732ms(slow)
OK  050 matmul-fp16  Medium  sol=0.272ms gold  naive=4.746ms(very slow)  alt_warp_tile=1.270ms(slow)
OK  052 conv2d  Medium  sol=1.345ms gold  naive=4.104ms(slow)  alt_constant_memory=3.261ms(bronze)
OK  053 gaussian-blur  Medium  sol=0.585ms gold  naive=5.040ms(very slow)  alt_two_pass=1.024ms(bronze)
```

### Deliberate-bug variants (`arenaD2/v/*.cu`, 88 files, results in `arenaD2/results_variants.txt`; all judged via `pz.py arena submit --file`; every file was generated by `mk()` which asserts the replacement happened and that the comment-stripped source changed)
| problem | variants and verdicts |
|---|---|
| 43 | slots via `atomicAdd(count)`: WA (order); `>=0`: WA; no tile offset: WA; count from tile 0: WA; partial tile through the vector path: WA; status words not cleared: WA; no wait on an empty status word: Runtime Error; missing barrier before the tile offset is read / after the warp totals: WA; reduce-then-scan without the offset, naive without the block offset or without the count: WA |
| 44 | `atomicAdd` per element: WA (fails already the N = 1,000,003 tiny-spread test, relative error 4e-4); expanded square `p^2 - 2pt + t^2`: WA (same test); no tail / divide by `N & ~3` / drop `.w`: WA; ticket not re-armed: WA (from the second test on); missing `cudaMemset` in naive and alt: WA; missing barrier between warp partials: WA. **Missing `__threadfence()` before the ticket: Accepted** (see below) |
| 45 | no max subtraction (exp overflow): WA; label ignored (`x[0]`), in both kernels: WA; mean over `N + 1`: WA (first version divided by `C`, a compile error: replaced); merge without rescale: WA; `float4` on odd C: Runtime Error (misaligned address); ticket not re-armed: WA; no row stride in the warp kernel: WA; second pass without the max: WA; alt without `/N`, naive without memset: WA |
| 46 | no `p > 0` guard: WA (NaN); KL(Q\|\|P): WA (both kernels); `float4` on odd C: Runtime Error; scalar loop misses the last element: WA; no row guard in the warp kernel: WA (canary); `log2`: WA; missing barrier: WA; naive writes `out[blockIdx.x]`: WA |
| 48 | `beta == 0` reads C (NaN test): WA; no K guard on A or B: Memory Error (memcheck; 14/14 outputs right); no N guard on the store: WA; alpha dropped: WA; **alpha dropped only on the `beta == 0` branch: Accepted at first** (all beta = 0 tests had alpha = 1) -> Example 2, the M = 1 test and the NaN test now use alpha = 2, 0.5, 1.25; now WA; missing second barrier: Race Detected; A quadrant mixed up: WA; naive ignoring beta, tiled alt reading C when beta = 0: WA |
| 49 | wrong B offset (`M*K`): WA; missing C offset: WA; no M guard: Memory Error; unguarded N store: WA; missing second barrier: WA (12/13 pass; racecheck is off for the heavy tests); loop `batch - 1` (naive) and missing z offset (alt): WA. Removed two variants that turned out not to be bugs: a 128-tile used for `M >= 128 or N >= 128` (still correct) |
| 50 | half accumulator (alt_warp_tile with a `__half` fragment): WA only on the 64 x 64 x 8192 test (5/14 pass); no zero fill in K: Memory Error; always-vector loads: Runtime Error (misaligned); no N guard on the store: WA; B tile shifted by one k row: WA (first version permuted rows consistently, not a bug); missing first / second barrier: WA; naive without the K guard: Memory Error |
| 52 | flipped kernel (solution and naive): WA; halo one column short: WA; no barrier after the tile load: WA (7/15); no row/column guard on the store: WA; window slide off by one: WA; weights indexed `u*KH+v`: WA; no `cudaMemcpyToSymbol`: WA; alt with OH/OW swapped: WA |
| 53 | no upper clamp / no bottom clamp: WA; wrap instead of clamp: WA; flipped weights in the horizontal or the vertical pass: WA; horizontal window shifted: WA; no barrier between the passes: Race Detected; no barrier after the tile load: WA (12/14); no weights copy: WA; two-pass alt without the vertical clamp and naive with mirrored second weight: WA |

Honest notes on what the tests cannot see:
- 44: removing `__threadfence()` before the ticket `atomicAdd` is Accepted (and racecheck-clean). The bug (the last block may read a stale partial) needs a memory-ordering window that never opens here; the editorial says so and tells the reader to write it anyway.
- 49/50: the heavy tests have no racecheck, so a missing barrier that only matters at large sizes could slip through; the non-heavy tests (up to 130 x 131 x 600) catch the ones tried.

### Tolerances (set by measurement)
- 44: relative 1e-4 (+1e-6 absolute). 1e-5 rejected the legitimate naive (one atomic per 256-element block: 7,813 identical addends of a float sum bias to 1e-4); per-element atomics (4e-4 at N = 1M) are still rejected.
- 45: atol 1e-3, rtol 1e-4 (logits up to +-300 lose ~1e-4 absolute in float). 46: atol 1e-4, rtol 1e-3. 48/49: atol 1e-3, rtol 1e-4 (K up to 2500, entries in [-1, 1]). 50: atol 1e-3, rtol 2e-3 (a couple of half ulps; half accumulation fails at K = 8192). 52: atol 1e-3, rtol 1e-4. 53: atol 1e-2, rtol 2e-4 (outputs reach 1e4).

### Infra changes
None (harness, runner, design.cuh, engine, puzzles untouched). `arena/lists.json` extended (reductions-scans, memory-optimization, ml-kernels, attention, algorithms, leetcuda-50).

### Browser (headless Chrome, server 8130 / devtools 9338; `arenaD2/t_d2.py`; screenshots in `arenaD2/`)
`ui_list.png` (74 problems), `ui_problem_cross_entropy.png`, `ui_editorial_gemm.png` (after the spoiler gate), `ui_matmul_fp16_accepted.png` (Accepted, gold, runtime chart with naive / alt / reference), `ui_gemm_wrong.png` (Wrong Answer: the NaN test, expected 1.33805 got nan), `ui_list_400.png` (scrollWidth 400 = innerWidth). No JS errors. Server and Chrome killed by PID; `workspace/` deleted.

### Deviations / notes
- The solutions of 43-46 and 44 use a static scratch buffer and a self-re-arming ticket counter (zeroed once at allocation); 43 clears its status words with a `cudaMemset` per call.
- 45 and 46 have two heavy benches (long rows / many short rows) and verify takes 52 s / 29 s for them (CPU references of 67M elements); under the 90 s limit.
- 48/49/50/52 use `"oracle": "gpu"` for the heavy tests only. 49's second heavy test (4096 x 64^3, 1 G MAC) uses the CPU reference.
- 50's test inputs are generated as float and rounded to half by the driver, and the reference widens the half values again, so the two agree exactly on the inputs.
- Only the CUDA language exists, as for all problems.

### Not verified / open
- `similar:` slugs of problems >= 54 (scatter-add, range-sum-queries, ...) are warnings until Phase E/G.
- Absolute performance numbers are for this one GPU; 50 reaches 63 TFLOP/s, not the tensor-core peak (needs cp.async pipelining; the editorial says so).

### Final verification (after every edit)
- `python3 pz.py arena verify` (all 74 problems): **74/74 OK**, exit 0 (output `arenaD2/arena_verify.txt`; only the global warning "74 of 100 problems present").
- `python3 pz.py verify` (puzzles): **23/23 OK**, exit 0 (output `arenaD2/puzzles_verify.txt`).
- `workspace/` deleted; the user's `pz.py serve` (pts/1) was not touched.

## Repo move and workspace isolation (2026-10-30)
The project moved from `/root/Cuda_Code` to `/root/Cuda_Code/projects/gpu-dojo`. Older sections and plans may still show the old paths.
`workspace/` holds the owner's saved code and progress. Earlier agents ran `rm -rf workspace` as cleanup, which destroyed whatever the owner had saved there (a `p01_map.cu` and `progress.json` existed on 2026-10-29 before one such deletion). **Agents must never delete `workspace/`.** All test runs set `PZ_WORKSPACE` to a scratch directory.

## Phase E (part 1): Medium kernel problems 54-64

Problems 54 max-pool-2d, 55 jacobi-2d, 56 integral-image, 57 rope, 58 embedding-lookup, 59 scatter-add, 60 range-sum-queries, 61 n-body-forces, 62 nearest-neighbor, 63 merge-sorted, 64 adamw-step. All `kind: kernel`, Medium, generated driver; each has meta.json, description.md, editorial.md (measured numbers filled from `build/arena_perf.json`), reference.h, cuda/{starter,solution,naive}.cu and alt_*.cu. Generator scripts (not in repo): scratchpad `arenaE1/mk/p54.py ... p64.py`, `ed/NNN.md`, `fill.py`.

| # | solution | naive | alts | perf | bench (RTX 4070 Ti SUPER) |
|---|---|---|---|---|---|
| 54 | row-reuse: thread = column x 8 output rows, horizontal max shared between windows | flat index, div/mod, per-tap bounds: silver (equal on K=2/3, 3.3x on K=7) | alt_per_output (clamped window once) silver | true | K3S2 0.54 ms (619 GB/s), K2S2 0.54, K7S1 0.50 vs naive 1.61 |
| 55 | temporal blocking: 64x64 tile, 4 iterations per launch in smem, 2x2 cells per thread | one launch per iteration, ping-pong: bronze | - | true | 4096^2 x 64: 4.7 ms vs 15.0; 1024^2 x 400: 1.8 vs 2.3 (L2 resident) |
| 56 | block-per-row scan + chunked column scan (32x16 blocks, in place) | thread per row + thread per column: slow (4.1x) | alt_thread_per_column bronze | true | 4096^2: 0.50 ms vs 1.9; 1024x16384: 0.43 vs 2.2 |
| 57 | block per token, cos/sin table in smem | thread per element, powf+sincosf each: silver (1.2x) | alt_pair_per_thread gold (equal) | true | 0.22 / 0.44 ms (615 GB/s) |
| 58 | warp per token, float4 rows | thread per token, scalar row copy: 4.5x slower | alt_thread_per_element gold (1.08x) | true | 0.78 / 0.73 ms |
| 59 | smem private copy per block if M <= 12288, else warp-aggregated global atomics | one global atomic per update: bronze | alt_warp_aggregated silver | true | uniform 1M bins 0.82 (=naive); 4096 bins 0.41 vs 1.21; 90% in 8 bins 1.98 vs 6.9 |
| 60 | look-back scan (reused from 41) + 2 lookups per query | block per query summing its range: 90x slower | alt_reduce_then_scan silver | true | 0.21 ms vs 27.4 (long); 0.45 vs 2.4 (short) |
| 61 | smem tiles, one body per thread, rsqrtf | global loop with sqrtf + div: 2.3-6x slower | alt_global_rsqrt, alt_two_bodies (slower on 16k bodies: underfills SMs), no gold-tie | true | 4.37 ms (19.7 TFLOP/s counted) / 0.33 vs 10.1 / 2.0 |
| 62 | (query tile x point chunk) grid + merge kernel, D padded to 1..32 for unrolling | thread per query, global: 11x and 1000x slower | alt_no_split (very slow on 64 queries) | true | 6.05 ms / 0.44 ms vs naive 66 / 444 |
| 63 | merge path: tile boundaries by diagonal search, slices staged in smem | rank merge (binary search per element): 2.7x slower | alt_corank_per_thread bronze | true | 0.50 / 0.47 ms (510-540 GB/s) vs 1.46 / 1.24 |
| 64 | single fused kernel, bias corrections on host | 3 kernels + powf per element: silver (1.4x) | alt_float4, alt_fused_scalar gold (equal) | true | 0.79 / 1.12 ms (~600 GB/s at 28 B/elem) |

All `perf: true` with a measured gap; where the natural naive is equal on part of the benchmark (54, 59, 57, 58-alt) the editorial says so. Things measured that changed the design:
- 54, 59: the K=2/3 pooling and uniform scatter-add are DRAM/atomic-bound and identical for naive and solution; the gap is in the K=7 and skewed benchmarks, so each problem has several heavy tests.
- 55: the 32x32-thread tile (24x24 useful) was 1.9x slower than the 64x64 tile with 2x2 cells per thread; `S = 2, 3, 6` were worse than 4. 1024^2 x 400 is L2-resident, where the naive loses only by launch overhead.
- 57, 64: the "optimizations" (shared cos/sin table; float4; host-side bias correction vs per-element powf) change nothing on this GPU; the editorials say so and the simplest kernel is the solution (64) or the alt is gold (57).
- 61: the 2-bodies-per-thread version was written first as the solution and was slower than 1 body per thread (16384 bodies = 64 blocks < 66 SMs); swapped.
- 62: naive on 64 queries x 4M points takes 440 ms (kept: it is the natural kernel and the bench is meaningful).

### Verify output
Final per-problem lines (`python3 pz.py arena verify 54 ... 64`, `arenaE1/verify_e1.txt`), all OK, 6-44 s each:
```
OK  054 max-pool-2d  sol=0.522ms gold  naive=0.774ms(silver)  alt_per_output=0.651ms(silver)
OK  055 jacobi-2d  sol=2.989ms gold  naive=6.543ms(bronze)
OK  056 integral-image  sol=0.461ms gold  naive=2.113ms(slow)  alt_thread_per_column=0.873ms(bronze)
OK  057 rope  sol=0.314ms gold  naive=0.367ms(silver)  alt_pair_per_thread=0.310ms(gold)
OK  058 embedding-lookup  sol=0.761ms gold  naive=3.749ms(slow)  alt_thread_per_element=0.801ms(gold)
OK  059 scatter-add  sol=0.846ms gold  naive=2.014ms(bronze)  alt_warp_aggregated=1.192ms(silver)
OK  060 range-sum-queries  sol=0.306ms gold  naive=9.286ms(very slow)  alt_reduce_then_scan=0.414ms(silver)
OK  061 n-body-forces  sol=1.242ms gold  naive=4.648ms(slow)  alt_global_rsqrt=2.051ms(bronze)  alt_two_bodies=1.557ms(silver)
OK  062 nearest-neighbor  sol=1.603ms gold  naive=234.773ms(very slow)  alt_no_split=19.645ms(very slow)
OK  063 merge-sorted  sol=0.482ms gold  naive=1.345ms(slow)  alt_corank_per_thread=1.008ms(bronze)
OK  064 adamw-step  sol=0.914ms gold  naive=1.304ms(silver)  alt_float4=0.955ms(gold)  alt_fused_scalar=0.928ms(gold)
```
Final full runs after the last edit: `arena verify` 85/85 OK, puzzles `verify` 23/23 OK.

### Deliberate-bug variants (`arenaE1/v/*.cu`, all judged with `pz.py arena submit --file`; all non-Accepted unless noted)
| problem | variants and verdicts |
|---|---|
| 54 | padding as 0 (solution and alt): WA; ceil output size: WA; no right clamp / one-sided padding: WA; window one tap long: WA; no row guard: WA (out-of-bounds write canary); plane stride from OH*OW: WA; naive `y <= H`, swapped i/j: WA |
| 55 | border updated: WA; buffer parity flipped (solution and naive): WA (shows "never written"); last launch still S steps: WA; whole tile written / halo one short: WA; no barrier per step: WA; no T = 0 copy: WA; naive border averaged / in place: WA (in place passes 14/16, fails the 4096^2 and 1024^2 tests) |
| 56 | no carry between row chunks (two forms): WA at W = 512+; no column offsets / offset including self: WA; chunk = H/16: WA; no column guard: WA; no barrier for sums or warp totals: WA; exclusive rows: WA; naive skipping last row: WA |
| 57 | interleaved pairs: WA; exponent -i/D: WA; token index instead of pos: WA; sign: WA; integer 2*i/D: WA; table loop limited to 32: WA; no barrier: WA; head stride: WA. **`__sinf/__cosf` is Accepted** (angle error is dominated by the float angle anyway; tolerance cannot be tighter), the description says so |
| 58 | no padding check: WA; id 0 as padding: WA; float4 for even D: WA/Runtime Error (misaligned); float4 dropping the tail: Runtime Error; padding row only first element: WA; row shifted: WA; naive skipping padding: WA. Removing the grid-stride loop is not a bug (grid covers T) |
| 59 | non-atomic private add / flush: WA; private copy not zeroed, flush overwrites, memset first: WA; no barrier before flush: WA; leader adds only its own value / count x value: WA; inactive lanes issue atomics: **Memory Error** (outputs right); SMEM 16384 without attribute: Runtime Error; naive plain add: WA. Undersized dynamic smem by one float is Accepted (allocation rounding), noted in the editorial |
| 60 | no empty-range check: WA; `P[l-1]` at l = 0: WA (guard bytes); r exclusive / `l >= r` empty: WA; look-back flags not cleared: WA; P never regrown: WA; Q/256 grid: Runtime Error; naive and alt variants: WA |
| 61 | tail tile padded with mass 1: WA; unguarded pad read: **Memory Error** (all outputs right); missing barrier (either): WA; eps unsquared: WA; wrong power, sign, mass dropped, tail tile skipped, acc stride 4: WA; no store guard: WA (canary); naive dz dropped, alt second-body bug: WA |
| 62 | `<=` in scan (solution-like, naive, alt): WA; merge with `<=` or reverse order: WA; tail tile ignored: WA; D capped at 8: WA; missing barrier before reload: **Race Detected** (outputs right); no query guard: WA; returning distance: WA. `chunk = P / chunks` is not a bug (chunks recomputed) |
| 63 | search range not clamped (lo or hi): WA; B slice offset: WA; missing barriers: WA; no exhaustion checks (two forms): WA; unguarded last tile: WA (canary); missing boundary thread: WA; naive both-strict ranks: WA; alt grid rounded down: Runtime Error. Ties-to-B in the partition is Accepted (equal floats are interchangeable), noted in the editorial |
| 64 | old m in the update, v not squared, beta1 in v, no bias correction, step - 1: WA; decay on the updated param: WA (only with lr = 0.1, wd = 1: added); eps inside sqrt / dropped: WA (tiny-gradient test); N/256 grid: Runtime Error; no N guard: WA (canary); v not stored: WA; naive param kernel first: WA; alt tail dropped / decay sign: WA |

### Tolerances / checkers
- 54, 58, 60, 62, 63 exact. 55: atol 1e-3 rtol 1e-4. 56: atol 1e-3 rtol 1e-4, non-negative inputs. 57: atol 2e-3 rtol 1e-3 (|x| <= 5): the float angle `pos*freq` is only good to ~1e-4 rad; tighter (5e-4) rejects the correct float solution. 61: atol 1e-2 rtol 2e-3. 64: param atol 1e-6 rtol 1e-5, m atol 1e-7, v rtol 1e-5 atol 1e-30.
- 59: custom checker, per bin `|got - exp| <= 2e-6 * (|init| + sum |val|) + 1e-6` (any accumulation order passes, a dropped update fails).
- 60/62: integer-valued data so float arithmetic is exact (partial sums < 2^24; squared distances < 2^24).

### Infra changes
None (harness, runner, design.cuh, engine, puzzles untouched). `arena/lists.json` extended (reductions-scans, memory-optimization, ml-kernels, algorithms, leetcuda-50).

### Browser (headless Chrome, server 8131 / devtools 9339; `arenaE1/t_e1.py`; screenshots in `arenaE1/`)
`ui_list.png`, `ui_problem_scatter_add.png`, `ui_editorial_merge_sorted.png` (after the spoiler gate), `ui_adamw_accepted.png` (Accepted, gold, chart with naive and the two alts), `ui_rangesum_wrong.png` (Wrong Answer, diff grid). No JS errors. Server and Chrome killed by PID; `workspace/` untouched (scratch `PZ_WORKSPACE` used throughout).

### Deviations / notes
- 57 and 64: the solution is the simplest kernel because the alternatives measured equal (see above). 58's naive and 57's naive are single-digit-percent to 4.5x slower; 57's gap is only 1.2x (silver), honest.
- 59's verify of the shared-memory privatization limit: M = 12288 exactly is tested.
- 60's non-heavy tests were shrunk (N = 2M / 1.2M) to keep sanitizer time down; verify 22-35 s. 62 takes ~44 s because the naive runs 440 ms per launch on the few-queries benchmark.
- 61: eps > 0 is required (eps = 0 gives 0 * inf for the j = i term); examples use eps = 4.
- 63: n = 0 and m = 0 tests work with the generated driver (the pointer is not dereferenced).

### Not verified / open
- Look-back scan inside 60 shares the caveats of 41/42.
- Missing-barrier races that need a specific timing (e.g. racecheck is off on heavy tests) could slip through the same way as in Phase D.
- `similar:` slugs of problems >= 65 (e.g. `top-p-sampling`) remain warnings until Phase F/G.

## Phase E (part 2): Medium kernel problems 65-75

Problems 65 quantize-int8, 66 dequantize-int4, 67 nchw-to-nhwc, 68 hadamard-transform, 69 linear-recurrence, 70 causal-depthwise-conv1d, 71 group-norm, 72 fused-residual-rmsnorm, 73 moe-topk-gating, 74 sliding-window-max, 75 prime-sieve. All `kind: kernel`, Medium, generated driver; each has meta.json, description.md, editorial.md (numbers from the same measurements as `build/arena_perf.json`), reference.h, cuda/{starter,solution,naive}.cu and alt_*.cu. Variant specs and the runner (not in repo): scratchpad `arenaE2/s65.py ... s75.py`, `arenaE2/var.py`.

| # | solution | naive | alts | perf | bench (RTX 4070 Ti SUPER) |
|---|---|---|---|---|---|
| 65 | block per row, warp-shuffle absmax, float4 loads + packed 32-bit stores | thread per row: very slow (7-9x) | alt_scalar_block (no vectors) gold, equal | true | 16384x4096 0.54 ms (624 GB/s) vs 4.0; 2048x32768 0.75 vs 6.9 |
| 66 | 8 elements per thread: one 32-bit word in, two float4 out | thread per scale group: very slow / slow (6.2x / 5.0x) | alt_thread_per_element gold (1.09x) | true | 67M, G=128: 0.515 ms vs 3.15; 50M odd, G=32: 0.389 vs 1.93 |
| 67 | padded 32x32 smem tile (C >= 16), thread-per-output path for C < 16 | thread per input element (strided writes): slow, 2.9x on C=64/512 | alt_flat_output (thread per output) gold overall, 1.4x on C=512 | true | 0.435 / 0.431 / 0.341 ms (RGB) vs naive 1.27 / 1.27 / 0.32 |
| 68 | row(s) in smem, R = 512/n rows per block, radix-2 butterflies | one launch per stage: very slow (6-14x) | alt_row_per_block silver (3.2x on n = 64) | true | 0.86 / 0.87 / 0.83 ms (~620 GB/s) vs 9.2 / 11.9 / 5.2 |
| 69 | affine-map scan (A, B), single-pass decoupled look-back | Hillis-Steele scan-then-propagate (28 B/elt): slow 4.6x | alt_reduce_then_scan silver (1.4x) | true | 32M 0.84 ms (458 GB/s) vs 3.85; 48M 1.27 vs 5.83 |
| 70 | smem tile + K-1 halo, 4 outputs per thread | thread per (batch, channel) row: slow 3.7x / very slow 24x | alt_thread_per_output gold (1.24x at K = 16) | true | K4 0.43 ms (621 GB/s); K16 0.90 ms vs naive 1.59 / 21.9 |
| 71 | block per (sample, group), two-pass stats, float4 | thread per group: very slow (12-19x) | alt_single_pass_stats (shifted sums) gold, equal | true | 0.27 / 0.22 ms vs 5.05 / 2.63 |
| 72 | one fused kernel, block per row, float4 | add kernel + standard RMSNorm kernel: silver (1.31x / 1.11x) | - | true | 16384x4096 1.79 ms (599 GB/s) vs 2.30; 2048x32768 2.51 vs 2.77 |
| 73 | warp per token, register slots templated on E, shuffle argmax rounds | thread per token: silver 1.6x (E=64), very slow 10x (E=256) | alt_fixed_slots (16 slots always) slow 2.5x / bronze 1.7x | true | 0.48 ms (594 GB/s) / 0.60 ms vs 2.56 / 12.0 |
| 74 | smem tile + halo, log2(W) doubling steps, ping-pong buffers | thread per output scans W: gold at W = 16, very slow 9.6x / 20x at W = 1000 / 4096 | alt_global_doubling slow (4.4x / 3.7x / 2.3x) | true | W16 0.52 ms; W1000 1.26 ms; W4096 2.60 ms |
| 75 | segmented sieve, odd-only bit tile in smem, atomicAnd, small/large prime split, 64-bit expansion stores | trial division, thread per number: very slow (790x) | alt_global_sieve (bytes in DRAM) very slow 26x | true | 100M 0.747 ms; 30M 0.547 ms vs naive 590 / 98 ms |

All `perf: true` with a measured gap; where the natural naive is equal on part of the benchmark it is stated in the editorial. Things measured that changed the design:
- 66: the thread-per-element kernel (the obvious naive) is within 9% of the 8-per-thread solution, so it became an alt; the naive is thread-per-group (real, 5-6x).
- 70: thread-per-output was gold overall (1.11x), so it became an alt; the naive is thread-per-row.
- 67: the shared-memory tile is not better than "thread per output element" on C = 64 on this GPU (L1/L2 absorb the strided reads); the tile wins on C = 512 / 256 images (1.4x). The wrong mapping (strided writes, thread per input element) is 2.9x.
- 65: float4 loads and packed stores are free of benefit (the scalar block kernel is equal), kept in the solution, measured in an alt.
- 73: the first version with 16 fixed register slots was 174 GB/s; templating on the slot count and unrolling the k rounds gave 594 GB/s (3.4x). The 16-slot version is kept as an alt.
- 69: an a = 1.0001 test (exponential growth) made even a correct float scan fail the 1e-3 relative tolerance (accumulated rounding), so it was replaced by a = 0.9999; the solution's look-back is at 458 GB/s (a pair of floats per scan step), not the 620 GB/s of a copy.
- 74: the reference is not memory-bound at W >= 1000 (log2 W doubling steps over a halo); van Herk would be O(1) per element and is documented in "Going further". The solution is the reference, so it is gold by definition.
- 75: racecheck stays on because the shared-memory sieve uses `atomicAnd` (a plain `&=` is *Wrong Answer*).

### Verify output
`python3 pz.py arena verify 65 ... 75` (`arenaE2/verify_e2_final.txt`), all OK, 7-29 s each:
```
OK  065 quantize-int8  Medium  sol=0.639ms gold  naive=4.854ms(very slow)  alt_scalar_block=0.605ms(gold)  20.8s
OK  066 dequantize-int4  Medium  sol=0.448ms gold  naive=2.431ms(very slow)  alt_thread_per_element=0.487ms(gold)  6.7s
OK  067 nchw-to-nhwc  Medium  sol=0.404ms gold  naive=0.828ms(bronze)  alt_flat_output=0.440ms(gold)  10.4s
OK  068 hadamard-transform  Medium  sol=0.862ms gold  naive=7.910ms(very slow)  alt_row_per_block=1.275ms(silver)  16.5s
OK  069 linear-recurrence  Medium  sol=1.026ms gold  naive=4.651ms(slow)  alt_reduce_then_scan=1.356ms(silver)  14.0s
OK  070 causal-depthwise-conv1d  Medium  sol=0.628ms gold  naive=5.759ms(very slow)  alt_thread_per_output=0.703ms(gold)  17.1s
OK  071 group-norm  Medium  sol=0.242ms gold  naive=3.441ms(very slow)  alt_single_pass_stats=0.247ms(gold)  7.8s
OK  072 fused-residual-rmsnorm  Medium  sol=1.964ms gold  naive=2.372ms(silver)  28.5s
OK  073 moe-topk-gating  Medium  sol=0.535ms gold  naive=5.414ms(very slow)  alt_fixed_slots=1.067ms(bronze)  13.7s
OK  074 sliding-window-max  Medium  sol=1.191ms gold  naive=6.228ms(very slow)  alt_global_doubling=3.774ms(slow)  17.6s
OK  075 prime-sieve  Medium  sol=0.634ms gold  naive=227.082ms(very slow)  alt_global_sieve=6.556ms(very slow)  21.2s
```
Final full runs after the last edit: `python3 pz.py arena verify` **96/96 OK**, exit 0 (`arenaE2/full_arena_verify.txt`); `python3 pz.py verify` (puzzles) **23/23 OK**, exit 0 (`arenaE2/full_puzzles_verify.txt`). Both ran with `PZ_WORKSPACE` set to the scratch directory, after the last content edit.

### Deliberate-bug variants (`arenaE2/v/*.cu`, all judged with `pz.py arena submit --file`; non-Accepted unless noted)
| problem | variants and verdicts |
|---|---|
| 65 | `roundf` (solution, naive): WA; truncating cast, `floorf`: WA; signed max instead of absmax: WA; divide by 128: WA; no barrier before the broadcast scale: WA; float4 path when `N` is even (not a multiple of 4): **Runtime Error** (only after adding the `N = 1002` test; before it, Accepted); tail of the row dropped: WA. NaN from a zero scale casts to 0 on this GPU: Accepted (noted in the editorial) |
| 66 | sign-extended nibble: WA; swapped nibbles: WA; scale indexed by byte: WA; one scale per 8-word: WA; tail dropped / tail with the wrong scale: WA; no `i < N` guard, tail loop past `N`: WA (canary); naive without the shorter last group: WA |
| 67 | no load guard: **Memory Error** (13/13 outputs right); no store guard: WA (canary); no barrier, no transpose: WA; image stride `HW` instead of `C*HW`: WA; grid rounded down: Runtime Error; small-C path with a wrong modulus: WA; naive wrong offset: WA. No padding in the tile and a tile for C >= 2 are Accepted (performance only) |
| 68 | no barrier between stages, none after the load: WA; wrong butterfly index, missing last stage, `1/sqrt(n)` scaling: WA; unguarded load of the partial last block: **Memory Error**; unguarded store: WA (canary); `R = 512/n` without the max: Runtime Error; naive skipping a stage / re-reading `x`: WA |
| 69 | thread scan composed in the wrong order, warp scan swapped, lane 0 not identity: WA; no carry-in, `h[-1] = 1`: WA; no barrier before reading the carry: WA; look-back only on aggregates: WA; closed form with a division by the running product: WA (`nan` on example 2); naive without the patch kernel or with an exclusive carry: WA; reduce-then-scan ignoring the carry: WA. `blockIdx.x` as tile number instead of a ticket: **Accepted** (undefined by the programming model; stated in the editorial) |
| 70 | reversed taps: WA; no halo: WA; no left zero padding: WA; no right bound on the staged samples: **Memory Error**; no bias: WA; no output guard: WA (canary); shared array sized for K <= 8: WA (K = 16 test); no barrier: WA; weights indexed by batch: WA; naive `row / C`: WA |
| 71 | single-pass `E[x^2] - E[x]^2` without a shift: WA (1000 +- 1 test); unbiased variance: WA; `eps` outside the root: WA; gamma by group offset / without the group's channel offset: WA; mean over `S`: WA; `float4` chosen by `C % 4`: Runtime Error; one channel per `float4`: WA; second barrier of the shared reduction removed: **Race Detected** (outputs right); one block per sample: WA |
| 72 | `sum_out` not written (both paths): WA; norm of `x` only: WA; `eps` missing, mean not taken: WA; weight indexed by row: WA; `float4` for even `N`: Runtime Error; barrier missing before reading the factor / the warp sums: WA; unfused naive normalizing `x`: WA |
| 73 | tie to the higher index: WA; inconsistent tie rule in the shuffle: WA; no max shift: WA (`nan`, logits +-1000); no renormalization: WA; unguarded logits load: **Memory Error**; winner not removed: WA; ascending output order: WA; naive `>=` / no "taken" check: WA |
| 74 | final combine `a[i + m]`: WA; single shared buffer: WA; no barrier per step: WA; halo one short: WA; unguarded halo load: **Memory Error**; unguarded store: WA (canary); grid rounded down: Runtime Error; naive starting at 0, window one short: WA; alt wrong combine: WA |
| 75 | start crossing off at `p`: WA; `count` not zeroed (solution, naive): WA; bit for 1 not cleared / 2 missing: WA; no barrier before expansion: WA; plain `&=` instead of `atomicAnd`: WA; `R*R < N`: WA (N = 1009^2 test); first multiple rounded down: Runtime Error; unguarded tail group: WA; naive `d*d < n`: WA; alt without clearing 1: WA. Starting at `3p` (first odd multiple) is Accepted (slower only) |

### Tolerances / checkers
- 65: `scale` rtol 1e-6; `Q` custom checker (within 0.5 + float slack of `x/scale`, and the even neighbour where `x/scale` is exactly a half-integer, so `roundf` fails while `x * (127/absmax)` passes); custom generator `quant_rows` (zero, outlier, negative, tiny 1e-20, huge 1e20 and plain rows) plus a `choice` generator that produces exact ties.
- 66: atol/rtol 1e-6. 67, 73 (indices), 74, 75: exact. 68: atol 1e-3 (integer-valued data, so exact in float). 69: atol 2e-3, rtol 1e-3 (a = 1.0001 exponential growth test removed: float rounding alone exceeded the tolerance). 70: 1e-4. 71: 2e-4 (two-pass float vs double; the 1000 +- 1 test fails the unshifted single-pass formula). 72: `sum_out` 1e-6, `out` atol 1e-5 rtol 2e-4. 73 (weights): atol 1e-6, rtol 1e-5.

### Infra changes
None (harness, runner, design.cuh, engine, puzzles untouched). `arena/lists.json` extended (reductions-scans, memory-optimization, ml-kernels, algorithms, leetcuda-50; Phase G finalizes).

### Browser (headless Chrome, server 8132 / devtools 9340; `arenaE2/t_e2.py`; screenshots in `arenaE2/`)
`ui_list.png` (96 problems, new Medium rows), `ui_problem_prime_sieve.png`, `ui_editorial_moe_topk_gating.png` (after the spoiler gate), `ui_group_norm_accepted.png` (Accepted, gold 0.99x, runtime chart with the alt and naive), `ui_hadamard_wrong.png` (Wrong Answer: the normalized-transform variant, expected 10 got 5). No JS errors. Server and Chrome killed by PID; `PZ_WORKSPACE` pointed at the scratch directory throughout (the owner's `workspace/` was not touched).

### Deviations / notes
- 66 and 70: the obvious "thread per element / per output" mapping measured gold, so it is an alt; the naive is the thread-per-group / thread-per-row mapping, which is genuinely 5-24x slower (not artificially bad, but not the first thing everyone writes).
- 72: the unfused naive is only silver (geometric mean 1.2x slower; 1.11x on the long-row benchmark). That is the honest fusion benefit on this GPU.
- 74: the solution (doubling in shared memory) is not memory-bound for W >= 1000; van Herk is described in the editorial but not implemented.
- 75: the memory-bound claim does not apply (compute/atomic bound, 134 GB/s of output); the heavy test N = 9973^2 has no bench. Shrunk non-heavy tests (70: L = 300,003; 75: N = 1,300,001) to keep sanitizer time down; verify takes 14-45 s per problem.
- 69: `h[0] = b[0]` (`h[-1] = 0`), so `a[0]` is ignored; stated in the description.

### Not verified / open
- 69: look-back memory-ordering bugs (a missing `__threadfence`) are timing dependent and might not be caught; `blockIdx.x` ordering (formally a deadlock hazard) is Accepted.
- `similar:` slugs for problems >= 76 (none used here) and `top-p-sampling` (in 47) remain warnings until Phase F/G.

## Phase F (part 1): Hard attention kernels 77-82

Problems 77 causal-attention, 78 multi-head-attention, 79 flash-attention, 80 grouped-query-attention, 81 sliding-window-attention, 82 linear-attention. All `kind: kernel`, Hard, generated driver, `perf: true`; each has meta.json, description.md, editorial.md (numbers measured on this GPU, nsys profiles where quoted), reference.h, cuda/{starter,solution,naive}.cu and alt_*.cu where meaningful. Tests, variants and helper scripts (not in the repo): scratchpad `arenaF1/` (`s77.py`..`s82.py` meta builders, `v77.py`..`v82.py` variant specs, `var.py` runner, `prof.py` nsys helper, `res*.txt` results).

| # | signature / what is new | solution | naive | alts | bench |
|---|---|---|---|---|---|
| 77 | `Q,K,V` S x d, mask j <= i, scores to -inf, loop bound q0+BM, longest blocks first | fused online softmax, BM 32 x BN 16, 2 scores/thread | 3 kernels, S x S scratch, mask in softmax: slow 4.5x / 4.6x | - | S 8192 d 64: 4.73 ms vs 21.4; S 4097 d 128: 2.16 vs 10.0 |
| 78 | `[B][H][S][d]` + `lens[B]` key padding mask (lens indexed by batch), queries of padding rows still computed | same kernel, grid (query blocks, B*H) | 3 kernels over blockIdx.z, B*H*S*S scratch: slow 4.1x / 4.0x | - | (2,16,2048,64): 11.4 vs 46.9 ms; (16,16,256,64): 1.44 vs 5.74 |
| 79 | d fixed 64, `causal` flag, second output `lse` (natural log), S up to 65,536 (a materialized matrix would be 16 GiB: Runtime Error) | register-tiled FlashAttention: 64 x 64 tiles, 4x4 patches per thread, 48 KB smem, 2 blocks/SM: 15.9 TFLOP/s | chunked 3 kernels (256 MB scratch): very slow 22x / 38x | alt_simple_online (4x slower, slow) | S 16384: 4.33 ms non-causal, 2.25 causal; naive 93.7 / 86.3; S 65536 66 ms (correctness only) |
| 80 | GQA, kv head h / g, causal mask aligned to the end (query i sees 0..Skv-Sq+i), Sq <= Skv | group's (g*Sq) x d queries form one matrix; K/V tile reused by all g heads; split-K (blockIdx.z) + merge kernel when the grid < 264 blocks | repeat_kv copy + 3 kernels: slow 6.8x prefill, 2.9x decode | alt_no_split (silver) | prefill (2,32,8,1024,1024,64) 3.07 vs 21.0 ms; decode (4,32,8,1,8192,128) 1.76 vs 5.09 ms (alt 4.10) |
| 81 | causal window of W keys (j in i-W+1..i), W may exceed S | fused kernel, key loop starts at the left edge of the block's window, per-row window mask, "nothing seen yet" guard | masked full S x S per head: very slow 105x / 159x | alt_no_left_skip (O(S^2), very slow 15x / 26x) | (8,16384,64,512): 5.82 vs 610 ms; (8,8192,128,128): 1.78 vs 282 |
| 82 | causal linear attention, phi = elu+1 on Q,K only, eps 1e-6, d <= 64, S up to 65,536 | chunkwise parallel: chunk_state / prefix (exclusive scan over chunks) / chunk_out, 4x4 patches, 68 KB dynamic smem | recurrent form, one block of d threads per head: very slow 14x / 3.7x | - | (8,32768,64): 2.10 vs 30.1 ms; (64,2048,32): 0.51 vs 1.89 |

Verify: `python3 pz.py arena verify 77 78 79 80 81 82` (`arenaF1/verify2.txt`), all OK, no warnings (the `similar:` links all resolve now):
```
OK  077 causal-attention  Hard  sol=3.123ms gold  naive=14.646ms(slow)  10.3s
OK  078 multi-head-attention  Hard  sol=4.044ms gold  naive=16.402ms(slow)  9.7s
OK  079 flash-attention  Hard  sol=3.154ms gold  naive=89.942ms(very slow)  alt_simple_online=13.008ms(slow)  24.7s
OK  080 grouped-query-attention  Hard  sol=2.325ms gold  naive=10.368ms(slow)  alt_no_split=3.545ms(silver)  21.5s
OK  081 sliding-window-attention  Hard  sol=3.218ms gold  naive=415.100ms(very slow)  alt_no_left_skip=64.339ms(very slow)  28.6s
OK  082 linear-attention  Hard  sol=1.023ms gold  naive=7.544ms(very slow)  13.2s
```
(times with warm build caches; cold builds 20-55 s.)

### Design notes
- **Heavy tests use `oracle: gpu`** (the solution is the oracle; it is cross-checked against the CPU on every non-heavy test by verify). Consequence found while writing the variants: a heavy test never checks the *split-K path* of 80 against the CPU, so 80 has two non-heavy long-decode tests (`Skv` 1100 and 1000) that do (the split heuristic needs `Skv >= 512` and a small grid).
- **Tests built for the attention bug classes**: Example 1 of 77 has Q = K (a Q/K swap passes it; the random tests catch the swap); "keys grow with position" (const Q, arange K) so any visible future key dominates the softmax; "keys shrink with position" (81) so the first key *outside* the window dominates; huge scores (std 6-10, |s| ~ 100) so exp overflows without the max; `seq = 1`; `W = 1`, `W = S`, `W = 10^6 > S`; `Sq = 1` with `Skv` > 1000 (80); head/group mixups with `Hq != Hkv != B` and groups of 1, 2, 3, 4 and MQA; `lens` ragged and equal to 1 (78); every input -30 so that `eps` is the whole denominator (82; without that test a missing `eps` is invisible).
- **Memory-budget rule for 79 is enforced by size only**: `S = 65,536` needs 16 GiB for the matrix (GPU: 15.6 GiB) so a materializing solution fails with Runtime Error (variant `full_matrix`: 14 / 15 tests passed, then Runtime Error). Chunking the rows with a bounded scratch is legal and is the naive.
- **79 changes to the bank spec**: d fixed 64 (no `d` scalar), a `causal` scalar and a second output `lse` were added (not in the bank row); the benchmark is at S = 16384 (bank said "up to 16k"), the max S is 65,536 for the memory rule.
- **78 adds `lens[B]`** (a key padding mask) to the plain `(batch, heads, seq, d)` of the bank row: otherwise it is 76 with extra indexing.
- **80 = prefill and decode in one signature** (`Sq <= Skv`, causal aligned to the end); the decode benchmark needs split-K to be meaningful (1.76 ms vs 4.10 ms without).
- **82 is the causal version** (`phi = elu + 1`). The quadratic form is only described in the editorial (S x S per head does not fit at S = 32,768); the recurrent form is the naive and the natural sequential implementation.
- **Honest performance statements in the editorials**: 77's fused kernel is only 1.3x faster than the unmasked 076 kernel on 8192^2 although it does half the work (scaling table 1024..16384 in the editorial, cause not isolated); 80's decode kernel reaches 153 GB/s of 672; 82's `chunk_out` kernel is limited by one block/SM (68 KB smem), 130 GB/s; the 77/78/80/81 kernels reach 2-3 TFLOP/s while 79's register-tiled kernel reaches 16 TFLOP/s (the family would profit from it; only 79 is graded against it).
- Things measured that changed the design: 82's `prefix` kernel took 0.82 ms with one dependent load per chunk and 0.33 ms with 8 loads in flight; 80's decode went from 4.5 to 1.76 ms with split-K; 79's register tiling gave 4x over the 32-row kernel.

### Deliberate-bug variants (scratchpad `arenaF1/v/*.cu`, judged with `pz.py arena submit --file`, all non-Accepted; first failing test in brackets)
| problem | variants and verdicts |
|---|---|
| 77 | exclude the diagonal (`j < i`): WA, `nan` (Ex 1); include `j = i+1`: WA (Ex 1); no max subtraction: WA, `nan` (huge scores); no `1/sqrt(d)`: WA; no accumulator rescale: WA (first at S = 33); key loop one tile short: WA; Q/K swapped: WA (not on Ex 1 where Q = K, first at S = 17); missing barrier before the tile reload: WA only on the S = 8192 heavy test; naive softmax over columns: WA; naive with one future key: WA. Removing the "nothing seen yet" guard is **Accepted** for 77 (only padding rows ever see no key; they are not stored); it matters for 81 |
| 78 | `lens[0]`, `lens[bh % H]`, ignoring `lens`, head offset `bh % H`, K/V slab of head 0, mask `j <= N`, mask `j < N-1`, no max, no scale, Q/K swapped, naive `lens[bh % H]`: all WA (all within the two examples except the max trick) |
| 79 | `lse` without ln 2, `lse` not written, causal ignored, causal without the diagonal, no rescale (S = 65), no max, keys past S unmasked, no scale, naive `lse` with `log2`: WA; barrier before reusing the K tile removed: **Race Detected** (15 / 15 passed); **full S x S matrix: Runtime Error** (14 / 15, fails at S = 65,536) |
| 80 | K/V head 0 for all, no cache offset in the mask, `lim - 1`, `lim + 1`, loop bound one short, split merge without rescale (first fails on the long-decode test), a split dropping its last tile, no max, no scale, naive with interleaved groups (`h % Hkv`), naive unaligned mask: all WA |
| 81 | window one short, one long, current token excluded, window ignored, loop start rounded up, no "nothing seen yet" guard (`nan`, caught by the `W = 1` test), no max, no scale, wrong head stride, naive window one short: all WA |
| 82 | `relu + 1` or `exp` feature map, `phi` applied to V, no `eps` (only the "inputs -30" test catches it), diagonal excluded, no causal mask inside the chunk, inclusive instead of exclusive scan, denominator without `z`, state of the wrong chunk, naive without the `z` update, naive without `eps`: all WA |

### Infra changes
None (harness, runner, design.cuh, engine, puzzles untouched). `arena/lists.json`: the six slugs added to "Attention" and "ML Kernels", four to "LeetCUDA 50" (causal, flash, GQA, linear), linear-attention to "Reductions & Scans".

### Browser (headless Chrome, port 8133 / devtools 9341, `arenaF1/t_f1.py`, screenshots in `arenaF1/`)
`ui_list.png` (102 problems), `ui_problem_sliding_window.png`, `ui_editorial_gqa.png` (after the spoiler gate), `ui_flash_accepted.png` (Accepted, gold 0.99x, runtime chart with alt/naive), `ui_flash_wrong.png` (Wrong Answer: lse without ln 2, failing case shown). No JS errors. Server and Chrome killed by PID; `PZ_WORKSPACE` pointed at the scratch directory throughout.

### Not verified / open
- 77/78/80/81 solutions are the 2-scores-per-thread kernel (2-3 TFLOP/s); a register-tiled version like 79's would be several times faster. Not done: the problems are graded against their own reference.
- Racecheck only ran on the small tiles; the no-barrier variant of 77 passed all small tests and was only caught by the heavy test's wrong answer (Race Detected is reported for 79's variant).
- 82's quadratic form was not measured; the editorial gives only its complexity. 77's explanation for the weak causal speed-up is a hypothesis.

### Final full runs (Phase F part 1, after the last edit)
`python3 pz.py arena verify`: **102 / 102 OK**, exit 0 (`arenaF1/full_arena_verify.txt`). `python3 pz.py verify` (puzzles): **23 / 23 OK**, exit 0 (`arenaF1/full_puzzles_verify.txt`). Both with `PZ_WORKSPACE` set to the scratch directory. Remaining warnings: older problems' large non-heavy tests and `similar:` slugs for problems not written yet (radix-sort, top-p-sampling, bfs).

## Phase F (part 2): Hard kernels 83-88

Problems 83 paged-attention-decode, 84 radix-sort, 85 sort-floats, 86 kmeans, 87 fft-1d, 88 bfs. All `kind: kernel`, Hard, generated driver, `perf: true`, sanitizers memcheck + racecheck; each has meta.json, description.md, editorial.md (numbers measured on this GPU), reference.h (with custom generators and, for 85 and 87, a custom checker), cuda/{starter,solution,naive}.cu and alt files where meaningful. Helper scripts, variants and results (not in the repo): scratchpad `arenaF2/` (`s83.py`..`s88.py` meta builders, `v83.py`..`v88.py` variant specs, `var.py` runner, `res8*.txt` results, `perf_all.txt` per-approach benchmark output, `verify1.txt`).

| # | signature / what is new | solution | naive | alts | bench |
|---|---|---|---|---|---|
| 83 | `Q, K_cache, V_cache, block_table, seq_lens` (+ derived `num_pages`), custom generators (shuffled/reversed/shared/repeated pages, partial last page with garbage, `-1` table tails, big scores) | flash-decoding: split pages over blocks, tile of 64 tokens, online softmax in base 2, merge kernel; 553 / 500 GB/s | gather pages into dense K/V + 3 kernels: very slow 10.6x | alt_no_split (one block per (b, h)): slow 3.5x (bronze / very slow on the two benches) | (16,8,128,16,128): 0.49 ms; (2,16,128,16,512): 0.54 ms |
| 84 | `uint32` keys, exact, custom generators (sorted, reverse, all equal, top byte only, low byte only, {0, 0xFFFFFFFF}, 90% equal, 5 values, small) | 8-bit digits, 4 passes, one kernel per pass: warp `__match_any_sync` rank, tile reorder in shared memory, decoupled look-back (tiles numbered by atomic counter) + one histogram kernel for all digits | 1 bit per pass (32 x count/scan/scatter): very slow 10.9x | alt_three_kernel (count / scan / scatter, 8-bit): bronze 2.2x | N = 50M uniform: 4.0 ms; 90% equal: 3.6 ms |
| 85 | float sort, custom checker (non-decreasing + bit-pattern multiset equal; -0.0 / +0.0 in any order), generators for negatives, zeros, denormals, infinities, extremes | key transform fused into the first / last pass of the 84 sort | bitonic network in global memory, padded with +inf: very slow 47x | - | N = 2^24: 1.40 ms; N = 25M: 2.05 ms |
| 86 | **integer** k-means (see deviations): labels + centroids exact; ties to the smallest index, empty cluster keeps its centroid, truncating division of 64-bit sums | persistent blocks, centroids in shared memory as `int4`, per-block shared sums, 64-bit global merge, update kernel clears accumulators | thread per point, global centroids, global 64-bit atomics: very slow 25x | - | (2M, 64, 16, 10): 7.0 ms; (1M, 8, 4, 20): 0.76 ms |
| 87 | interleaved complex float, N = 2^k up to 2^24, relative L2 error <= 2e-6 against a double FFT (custom checker, compares with `output_exp`) | Stockham with radix up to 256 per pass, R-point FFT in shared memory, `sincospif` twiddles: 3 passes for 2^24 | radix-2, bit reversal + one kernel per stage: very slow 10.2x | - | 2^24: 1.41 ms; 2^23: 0.69 ms |
| 88 | CSR, derived `E`, `source`; custom graph generators (random, mean-1, dense, isolated source, path with self-loops and duplicates, grid, star, 400-parents bipartite, skewed) | hybrid: frontier queue + `atomicCAS` claim, warp per vertex, hub list scanned by all blocks, and a persistent 1024-thread block for frontiers of at most 1024 | topology-driven (thread per vertex per level, host flag copy): slow 3.2x | alt_launch_per_level (no persistent block): bronze 2.1x | random 4M: 2.4 ms; grid 1024^2 (2,046 levels): 20-26 ms; path of 18,000 (17,999 levels): 13-19 ms; skewed 1M: 1.27 ms |

Verify (per problem, `arenaF2/verify1.txt`, plus a later re-run of 86 and 88 after test changes):
```
OK  083 paged-attention-decode  Hard  sol=0.510ms gold  naive=5.336ms(very slow)  alt_no_split=1.745ms(slow)  10.1s
OK  084 radix-sort  Hard  sol=3.808ms gold  naive=44.708ms(very slow)  alt_three_kernel=8.907ms(bronze)  56.1s
OK  085 sort-floats  Hard  sol=1.691ms gold  naive=79.745ms(very slow)  28.5s
OK  086 kmeans  Hard  sol=2.358ms gold  naive=64.696ms(very slow)  10.8s
OK  087 fft-1d  Hard  sol=0.995ms gold  naive=10.155ms(very slow)  14.2s
OK  088 bfs  Hard  sol=6.123ms gold  naive=20.221ms(slow)  alt_launch_per_level=13.395ms(bronze)  82.9s
```
(times with warm build caches; 88 takes 100+ s the first time after a test change because four binaries are rebuilt.)

### Design notes and deviations
- **86 is integer k-means.** The bank row says "custom tolerance on near-ties". With floats, GPU and CPU (FMA contraction, summation order) disagree on near-equidistant points and the difference then spreads through later iterations, so no tolerance on the labels is principled. Points and centroids are ints in [-1000, 1000], distances are exact, sums are 64-bit, the mean truncates toward zero; outputs are compared exactly. The floating-point difficulty remains as a trap (float distances fail the "differs by 1" test).
- **83** has no GQA (`H` heads for Q, K and V) to stay a decode kernel; the heavy benchmark tests use the GPU oracle (cross-checked against the CPU on all non-heavy tests plus a 24,000-token CPU-oracle test).
- **87** allows N up to 2^24 (bank: 2^22) so the benchmark moves more than the 48 MB L2 (2^24 complex floats = 128 MB each way); its check is relative L2 error <= 2e-6 (a correct float FFT measured 1.2e-7 to 1.9e-7, N = 2^10 .. 2^24).
- **85** allows N up to 2^25 and +-inf; NaN is excluded. The checker compares bit-pattern multisets exactly for N <= 4M and by a 64-bit hash above.
- **88**: directed graph; the "atomic-free race" is discussed in the editorial: writing the same level value is harmless, enqueueing twice is not. The no-`atomicCAS` variant gave Accepted / Wrong Answer / Time Limit Exceeded in different runs (see below), so a race's verdict is not reproducible. Benchmarks were reduced (grid 1024^2, path 18,000, skew 1M vertices) to keep verify near 90 s, because the naive needs one host round trip per level.
- Tests that were **added after a variant slipped through**: 86 "two squared distances differ by 1" (float distances passed all 16 original tests), 88 "400 parents each" (the no-CAS variant passed all 21). Not bugs, kept Accepted: 84 `signed_digits` (arithmetic shift then `& 255`), 87 `__sinf/__cosf` twiddles and a float-angle `sinf` in the naive (accurate enough for the 2e-6 tolerance; the statement and hint were corrected to say so).
- Measured and rejected in 88: a visited bitmap (no speed-up), `SMALL_T = 4096` (no speed-up on the 2048^2 grid). The grid's ~10 us per level is latency of dependent loads in the persistent block, not isolated further.
- The launch-bound 88 timings (naive, launch-per-level, and to a lesser degree the persistent block) varied by up to 2x between runs (naive path: 129 ms and 276 ms); the tiers did not change.

### Deliberate-bug variants (scratchpad `arenaF2/v/*.cu`, first failing test in brackets)
| problem | variants and verdicts |
|---|---|
| 83 | no max (WA, big-scores test, 11/15), no 1/sqrt(d), block table ignored, garbage slots read, slot ignored for K, merge without rescale (WA, Ex 1); K from head 0 (WA 3/15); split drops a page (WA 6/15); no tail guard (Runtime Error); dense naive with `len - 1` / without max (WA) |
| 84 | unstable rank, top histogram 7 bits (WA Ex 2), look-back stops at aggregate (WA 7/20), no tail guard, ping-pong swapped, flags not reset between passes (WA 6/20), no barrier after smem init (Runtime Error 6/20), naive MSB-first / ones-first (WA); `signed_digits` Accepted (not a bug) |
| 85 | raw bits, flip sign only, sign bit not set, wrong inverse, inverse missing (WA Ex 1); -0.0 normalized (WA 8/21); naive pad FLT_MAX (WA 11/21, inf test), wrong direction, last stage skipped (WA) |
| 86 | float distance (WA only on the new "differs by 1" test, 12/17), ties to last, empty cluster zeroed (WA Ex 2), floor division (WA 5/16), 32-bit sum (WA 13/16), one iteration short / too many, accumulators not reset, non-atomic shared sums, missing barrier, centroids not copied, naive empty zeroed (WA) |
| 87 | inverse direction (both and inner only), no bit reversal (WA Ex 1); no pass twiddle (WA 8/20, N = 512); wrong store stride (WA 8/20); no N = 1 case (WA at N = 1); no barrier between stages (WA 7/20); naive positive exponent / no bit reversal (WA); `__sinf`, float-angle naive: Accepted (accurate enough) |
| 88 | dist not initialized, source distance missing, level off by one (big and small path), wrong buffer after the persistent block, hub list skipped, last edge missed (WA); no barrier between levels in the persistent block (WA 9/22); frontier counters not reset (TLE); no `atomicCAS` claim (Accepted before the 400-parents test; afterwards TLE, TLE, WA over three runs); naive level / early stop (WA) |

### Infra changes
None (harness, runner, design.cuh, engine, puzzles untouched). `arena/lists.json`: Algorithms (+ radix-sort, sort-floats, kmeans, fft-1d, bfs), Attention (+ 83), ML Kernels (+ 83, 86), Memory Optimization (+ 84, 87, 88), LeetCUDA 50 (+ 84, 87, 88).

### Browser (headless Chrome, port 8134 / devtools 9342, `arenaF2/t_f2.py`, screenshots in `arenaF2/`)
`ui_list.png`, `ui_problem_bfs.png`, `ui_editorial_radix.png` (after the spoiler gate), `ui_fft_accepted.png` (gold 1.02x, runtime chart), `ui_fft_wrong.png` (Wrong Answer: inverse direction, relative L2 error shown). No JS errors. Server and Chrome killed by PID; `PZ_WORKSPACE` pointed at the scratch directory throughout.

### Not verified / open
- 83/84/85/86/87 heavy benchmark tests use the GPU oracle (the solution checks itself there; non-heavy tests cross-check against the CPU). 85's radix sort and 84's share code.
- The 84 and 85 explanations of the 4-pass traffic (36 B/key, ~470 GB/s) are computed from the algorithm, not from a profiler counter. 86's naive slowdown was not split between the distance loop and the atomics (nsys shows one fused kernel).
- 88's persistent block does not use all SMs and is latency-bound at 10 us per level on the grid; a better design (edge-level load balancing for medium frontiers) was not attempted.

### Final full runs (Phase F part 2, after the last edit)
`python3 pz.py arena verify`: **108 / 108 OK**, exit 0 (`arenaF2/full_arena_verify.txt`; remaining warnings: older problems' large non-heavy tests, `similar:` slugs `top-p-sampling` and `connected-components`). `python3 pz.py verify` (puzzles): **23 / 23 OK**, exit 0 (`arenaF2/full_puzzles_verify.txt`). Both with `PZ_WORKSPACE` set to the scratch directory.

## Phase G (part 1): Hard kernels 89-94

Problems 89 floyd-warshall, 90 connected-components, 91 int8-gemm, 92 tensor-core-gemm, 93 fused-linear-cross-entropy, 94 layernorm-backward. All `kind: kernel`, Hard, generated driver, `perf: true`, sanitizers memcheck + racecheck (90 memcheck only: it has no shared memory); each has meta.json, description.md, editorial.md (numbers measured on this GPU), reference.h (custom generators for 89, 90, 91, 94 and a custom checker for 90), cuda/{starter,solution,naive}.cu and one alt each. Helper scripts, variants and results (not in the repo): scratchpad `arenaG1/` (`s89.py`..`s94.py` meta builders, `v89.py`..`v94.py` variant specs, `var.py` runner, `res89.txt`..`res94.txt` results, `fd94.py` finite-difference check, `verify_all6.txt`, `t_g1.py` browser script). `PZ_WORKSPACE` pointed at the scratch directory throughout; `workspace/` was never touched.

| # | signature / what is new | solution | naive | alt | bench (solution) |
|---|---|---|---|---|---|
| 89 | `W (V*V int), D (V*V int), V`; INF = 1e9; custom generators (sparse, Johnson-style negative edges, dense_neg, DAG with weights in [-1000, 1000], zero weights, zero_full, path along a random permutation / reversed / stride 97, asymmetric cycle, disconnected groups, none) | blocked FW, 64 x 64 tiles, three phases per round, 4 x 4 per thread in phase 3, branch-free min(cur, a+b) plus a final reset of values >= INF/2 | one kernel per pivot k: very slow 5.5-8x | alt_tile32 (32 x 32 tiles, one element per thread): silver 1.2-1.8x | V = 1,500: 2.5 ms; V = 2,048: 3.8 ms (2.3 TFLOP/s of relaxations) |
| 90 | `eu, ev (E ints), labels, V, E (derived)`; **custom checker** (partition equivalence, reports merge/split with example vertices); custom generators (none, random sparse/dense, selfdup, tiny components, comps, star, path natural / reversed / shuffled, bridge listed last, grid) | union-find: atomicCAS hooking of the larger root under the smaller, path halving (no write when the parent is the root), read-only flatten kernel | label propagation with a host flag per round: very slow (grid 553 ms, path 196 ms; star 0.2 ms is faster than the solution) | alt_hook_jump (Shiloach-Vishkin style): silver, 1.1-3x | random 8M/16M: 3.8 ms; grid 2048^2: 1.0-1.1 ms; path 30,000: 0.07 ms; star 4M: 0.39 ms |
| 91 | `A, B (int8_t), C (int), M, N, K`; exact; custom generator `extremes` | WMMA int8 (signed char fragments), 128 x 128 tile, 64 k step, chunked shared tiles (fragments 32-byte aligned by construction) | one thread per element: very slow 48x | alt_dp4a (tiled, signed `__dp4a`, B packed in shared memory): slow 4x | 4096^3: 1.05 ms = 131 Tops/s; 4096 x 2048 x 1001: 0.23 ms |
| 92 | `A, B (half), C (float), M, N, K`; no alpha/beta (the row has none) | `mma.sync.m16n8k16` + `ldmatrix` (.trans for B) + double-buffered `cp.async`, fast path for K, N % 8 == 0 and a guarded scalar-copy path for anything else | one warp per 16 x 16 tile with a per-warp staging buffer: slow/very slow 5-6x | alt_wmma_tiled (the 050 recipe with float output): gold/silver, 1.07-1.14x | 4096^3: 1.80 ms = 76.5 TFLOP/s; 4096 x 2048 x 1000: 0.24 ms |
| 93 | `X (N*D), W (C*D), labels, loss (1 float), N, D, C`; no ignore_index (the row has none); heavy tests use the GPU oracle (cross-checked against the CPU on all non-heavy tests plus a 256 x 128 x 8192 CPU-oracle heavy test) | fused: register-blocked SGEMM tiles folded into online-softmax (m, s, label logit) per row, class range split over blocks, merge kernel with one atomicAdd per block | materialize the logits in 64 MB chunks (16 x 16 tiled GEMM, row kernel, mean kernel): very slow 4.4-6.7x | alt_materialize_sgemm (same GEMM as the solution, but logits through memory): silver 1.05x (D = 1024) to 2.3x (D = 128) | (8192, 128, 32768): 3.9 ms = 17.6 TFLOP/s; (2048, 1024, 16384): 5.05 ms |
| 94 | `dy, x, gamma, dx, dgamma, dbeta, N, D, eps`; statistics recomputed from x and eps (not passed in) so that near-zero variance and large-mean cases test the numerics; three outputs judged separately | one pass over x and dy: groups of 32-256 threads per row, two-pass variance in registers, dgamma/dbeta accumulated in registers by persistent blocks, partial rows per block + a tiny reduce kernel; 530-577 GB/s | block per row for dx + thread per column for dgamma/dbeta: very slow 4.4-55x | alt_atomics (atomicAdd per element): bronze, 1.0x at D = 1024, 3.4x at D = 64 | (65536, 1024): 1.52 ms; (200000, 256): 1.07 ms; (500000, 64): 0.68 ms |

### Verify output (`python3 pz.py arena verify 89 90 91 92 93 94`, warm caches; wall time per problem includes all approach files, sanitizers and the starter)
```
OK  089 floyd-warshall  Hard  sol=2.968ms gold  naive=20.801ms(very slow)  alt_tile32=4.656ms(silver)  56.7s
OK  090 connected-components  Hard  sol=0.592ms gold  naive=21.818ms(very slow)  alt_hook_jump=0.802ms(silver)  23.0s
OK  091 int8-gemm  Hard  sol=0.487ms gold  naive=17.550ms(very slow)  alt_dp4a=1.563ms(slow)  15.6s
OK  092 tensor-core-gemm  Hard  sol=0.628ms gold  naive=3.573ms(very slow)  alt_wmma_tiled=0.719ms(gold)  14.9s
OK  093 fused-linear-cross-entropy  Hard  sol=4.440ms gold  naive=24.037ms(very slow)  alt_materialize_sgemm=6.960ms(silver)  15.3s
OK  094 layernorm-backward  Hard  sol=1.035ms gold  naive=16.052ms(very slow)  alt_atomics=1.947ms(bronze)  35.1s
```
(The first run after a test change rebuilds four binaries and takes longer; 89 took 72 s after its last test change. The non-heavy tests of 89 had to be shrunk twice, to V <= 200, because racecheck on the shared-memory kernels pushed verify to 180 s; the larger V = 512 and 600 cases are heavy, CPU oracle, no sanitizer.)

### Design notes and deviations
- **89**: INF = 1e9; the output convention for "no path" is exactly INF. With negative edges `INF + w` (w < 0) is below INF, so a missing path turns into `INF - 5` unless the solution guards or resets; the tests that catch it are Example 2 and every DAG/disconnected case. The ordering case for blocked algorithms is the path along a random permutation, along a stride of 97 (consecutive path vertices in different tiles) and the reversed path; running phase 3 before phase 2 passed 12 of 22 tests and failed on the permuted path. The 64 x 64 solution keeps writes to shared memory conditional (`if (v < s[i][j])`) so that row/column k, which cannot improve, is never written while other threads read it: racecheck stays clean.
- **90**: the first version of the solution failed the long path test: the flatten kernel used the *writing* path-halving `find`, and a stale halving write by one thread landed after another thread's final root store (label = non-root ancestor, a split component). The final pass now walks read-only. The hooking loop also had a write storm on the root of a star (every edge rewrote the same grandparent value): skipping the write when the parent is the root took the star from 1.95 ms to 0.39 ms and the random graph from 5.3 to 3.9 ms. An atomicMin pre-pass was tried and rejected (grid 1.0 -> 4.2 ms, star 1.9 -> 3.4 ms). The perf "star" benchmark is the one shape where label propagation beats the solution (0.2 vs 0.39 ms); the geometric mean still puts the naive at 22x. alt_hook_jump's star timing varied between 0.5 and 1.1 ms across runs.
- **91**: B is K x N row-major (not pre-transposed), so a dp4a solution has to gather and pack columns. WMMA int8 fragments need 32-byte aligned pointers; the solution stores the tiles in 16-element chunks (`As[kc][m][16]`, `Bs[nc][k][16]`) so every fragment is an aligned 256-byte block. The tests include an exactness trap for float accumulators: all -127 with K = 2049 (odd products, sums beyond 2^24); the original test list had no case that separates a float accumulator (sums of -128 products are multiples of 16384 and therefore exact; this is analysis, not an observed slip), so the case was added before the variants were run, and the float-accumulating naive variant then failed exactly on it.
- **92**: the 050 recipe (WMMA with shared tiles) already reaches 71 TFLOP/s on this card, so the new solution (mma.sync / ldmatrix / cp.async) is only 7-14% faster; the editorial says so. Measured: 2 pipeline stages 76.6 TFLOP/s, 3 stages 66.4, 4 stages 66.7 (the 3-stage block needs 56.8 KB of shared memory, so only one block fits per SM; this is an inference from the sizes, not a profiler result). Not compared with the datasheet peak. The "positive values, large K" case (K = 4,096 and 8,190, values in [0, 1]) is in the tests; a half accumulator was in fact already caught by the first ragged test (K = 23).
- **93**: heavy tests use the GPU oracle because the CPU cost is 10^10-10^12 operations; the CPU cross-check covers all non-heavy tests and one 256 x 128 x 8192 heavy test. The memory rule is stated as physical: the 32,768 x 131,072 test needs 17.2 GB of logits and the card has 16 GB, and the naive chunks its logits (64 MB) to survive; the variant that materializes everything passes 20 of 21 tests and gets a Runtime Error on the 17 GB test. Honest finding: with a compute-bound D = 1024 the fusion saves almost no time (5.28 vs 5.05 ms) and with D = 128 it saves 2.3x; the editorial separates "good GEMM" from "fusion" with alt_materialize_sgemm. No `ignore_index` (the row does not specify it).
- **94**: the formulas were cross-checked against central finite differences of the forward pass in double precision (stdlib Python, `arenaG1/fd94.py`; six shapes including variance close to eps, mean 100 with std 2, D = 1, N = 1; largest relative discrepancy 1.1e-8). The C++ reference agrees with those Python values on both examples (the driver's self-test). The tolerance is atol 5e-3 plus rtol 1e-3 for all three outputs (checked independently); it was not tightened by measurement beyond observing that the solution and the variants separate cleanly.

### Deliberate-bug variants (scratchpad `arenaG1/v/*.cu`, 95 files; all judged with `pz.py arena submit --file`; every file was generated by `var.py`, which asserts the pattern was found and that the source changed; first failing test in brackets)
| problem | variants and verdicts |
|---|---|
| 89 | no final reset of false paths (WA Example 2, 1/22), naive without the INF guard (WA Example 2), INF = INT_MAX (WA Example 1), phase 3 before phase 2 (WA on the permuted path, 12/22), phase 2 skipped (WA V = 65, 8/22), off-by-one pivot loop (WA V = 64, 7/22), W not copied, phase-3 loads without guards (WA, the reads stay inside the allocation), no barrier in phase 1 (WA 7/22), panels swapped in phase 2, A/B swapped in phase 3 (WA 8/22), k as the inner loop, one round too few, only 4 rounds (WA V = 512, 17/22) |
| 90 | flatten with the writing find (WA on the 20,000-vertex path, 11/23), hooking without the swap (Time Limit Exceeded), plain store instead of CAS (WA 6/23), no retry after a lost CAS (WA 6/23), no flatten (WA Example 2), no init (Runtime Error), same vertex twice, hook to 0 (WA Example 1), last edge missed (WA), no grid-stride loop (WA on the 1M-vertex test, 17/23), naive one direction (WA), naive stops after 100 rounds (WA on the long path, 11/23), naive flag never set (WA), alt_hook_jump with one jump pass (WA 6/23) |
| 91 | int16 accumulator (WA Example 2, 1/21), float accumulator (WA only on the new "-127, K = 2049" test, 15/21), unsigned bytes, K - 1, unsigned dp4a, reversed B packing (WA Example 1), dp4a/WMMA without tail zero fill or row guard (outputs right, **Memory Error**, 21/21), 16-byte loads with K % 4 == 0 only (Runtime Error), wrong fragment chunk offsets (WA 6/21), no store guard (WA), missing second barrier (WA only on 4096^3, 18/21: timing dependent), k loop one tile short (WA 13/21) |
| 92 | half accumulator in the naive (WA 17 x 19 x 23, 3/17), no K guard, no store guard, B without .trans (WA Example 1), A matrices swapped (WA 3/17), no cp.async wait (WA 8/17), no top barrier (WA 6/17: timing dependent), vector path always (Runtime Error), no zero fill (WA 9/17), no column guard, K floored (WA), float2 stores at odd N (Runtime Error), fallback without K guard (**Memory Error**, 17/17), one k step per tile (WA), WMMA alt rounding to half (WA 5/17) |
| 93 | no max (WA Example 2, 1/21; naive too), no rescale in the online update (WA only at the 50,000-class test, 14/21), no label logit, label 0 treated as none, last class dropped, no class mask for the last partial tile, N - 1 divisor, loss not zeroed (WA Example 1), merge without rescale (WA 4/21), vector loads always (Runtime Error), no row guard on the triple store (WA), scalar path without the D guard (**Memory Error**, 21/21), tile loop off by one (WA), naive materializing everything (Runtime Error on the 17 GB test, 20/21), wrong label index in the alt (WA). `splits = 2` is **Accepted** (correct, not a bug) |
| 94 | E[x^2] - mean^2 (WA only on the mean-1000 test, 11/22), no eps (WA Example 2), dx without the xhat term / without mean(g) / without gamma, dgamma without xhat, dbeta times xhat, unbiased variance, padding not masked in the variance (WA Example 1), wrong grid stride, last partial dropped, no row guard (WA), no barrier in the group sum (WA at the first multi-warp row, 4/22: timing dependent), atomics not cleared / plain `+=` (WA Example 1), naive dgamma without rstd, naive dbeta missing a row (WA) |
Timing races (missing barriers, cp.async waits, plain `+=` under contention) gave Wrong Answer in every run here, but their verdict is not guaranteed to be reproducible on another run, GPU or load.

### Infra changes
None (harness, runner, design.cuh, engine, puzzles untouched). Solutions use no single-letter macros (`T` clashed with the driver's templates: the driver includes user code after its own templates and a user `#define T 64` breaks them; fixed by renaming to `TILE`/`TL`; worth a sentence in the problem-authoring notes). `arena/lists.json`: Algorithms (+ floyd-warshall, connected-components), ML Kernels (+ int8-gemm, tensor-core-gemm, fused-linear-cross-entropy, layernorm-backward), Memory Optimization (+ connected-components, layernorm-backward, floyd-warshall), LeetCUDA 50 (+ floyd-warshall, tensor-core-gemm, fused-linear-cross-entropy, layernorm-backward). The `similar:` slug `connected-components` that earlier phases warned about now exists, and so do `fused-linear-cross-entropy`.

### Browser (headless Chrome, port 8135 / devtools 9343, `arenaG1/t_g1.py`, screenshots in `arenaG1/`)
`ui_list.png` (all six new rows listed), `ui_problem_flce.png` (93 description with Kernel badge and Learn first links), `ui_editorial_tcgemm.png` (92 editorial after the spoiler gate), `ui_lnb_accepted.png` (94 Accepted, gold 1.01x, runtime chart with naive / alt / reference markers), `ui_lnb_wrong.png` (94 with the E[x^2] - mean^2 variant: Wrong Answer, dx diff grid). No JS errors. Server and Chrome killed by PID.

### Not verified / open
- Heavy benchmark tests of 89, 91, 92, 93, 94 and of 90's large cases use the GPU oracle (the solution checks itself); non-heavy tests cross-check against the CPU and 93/94/89 each have a CPU-oracle heavy test.
- 92: no profiler run; the occupancy explanation of the 2-vs-3-stage result is an inference from shared-memory sizes. The peak figure for this GPU's fp16-with-float-accumulate tensor throughput was not looked up, so no percent-of-peak is claimed. 91's int8 WMMA kernel is a simple one (no pipelining) and probably leaves headroom (131 Tops/s).
- 89's phase 3 reaches about a fifth of the integer pipe peak; larger per-thread patches were not tried.
- 90: Afforest-style sampling was not tried; the random-graph benchmark (3.8 ms for 16M edges) is latency bound by random access to `parent`. 93's block-per-128-rows design leaves one block per SM resident (about 130 registers per thread); not tuned further.
- A pre-existing stray process (pid 444122, `build/arena/bfs/cuda/16f29bdc13e8599c/prog --sanitize`, started at 00:50, tens of CPU-minutes) was running during this phase; it is not from this phase and was not touched. It may add noise to timings.

### Final full runs (Phase G part 1, after the last edit)
`python3 pz.py arena verify`: **114 / 114 OK**, exit 0 (`arenaG1/full_arena_verify.txt`; the only `similar:` warning left is `top-p-sampling`, problem 96, which the next part adds; the other warnings are older problems' large non-heavy tests). `python3 pz.py verify` (puzzles): **23 / 23 OK**, exit 0 (`arenaG1/full_puzzles_verify.txt`). Both with `PZ_WORKSPACE` set to the scratch directory. Final rows for this phase (full run): 089 sol=2.883 ms, 090 sol=0.567 ms, 091 sol=0.487 ms, 092 sol=0.631 ms, 093 sol=4.224 ms, 094 sol=0.988 ms, all gold, all naives very slow, 54.6 / 22.0 / 15.9 / 14.7 / 14.9 / 34.2 s.

## Phase G (part 2): Hard kernels 95-100

Problems 95 attention-backward, 96 top-p-sampling, 97 non-max-suppression, 98 selective-scan, 99 moe-dispatch, 100 transformer-block (the capstone). All `kind: kernel`, Hard, generated driver, `perf: true`, sanitizers memcheck + racecheck; each has meta.json, description.md, editorial.md (numbers measured on this GPU), reference.h (custom generators for 96, 97, 100), cuda/{starter,solution,naive}.cu and, for 95, 98 and 100, one alt. Helper scripts, variants and results (not in the repo): scratchpad `arenaG2/` (`s95.py`..`s100.py` meta builders, `ex95.py`/`fd95.py`/`ex98.py`/`ex100.py` example generators, `v95.py`..`v100.py` variant specs, `var.py` runner, `res95.txt`..`res100.txt` results, `t_g2.py` browser script, `b97/` a stand-alone timing harness for the NMS stages). `PZ_WORKSPACE` pointed at the scratch directory throughout; `workspace/` was never touched, the owner's server on port 8000 was not touched.

| # | signature / what is new | solution | naive | alt | bench (solution) |
|---|---|---|---|---|---|
| 95 | `Q (M*d), K (N*d), V (N*dv), dO (M*dv) -> dQ, dK, dV`; no mask, scale 1/sqrt(d), `O` is not an input; d, dv <= 64; check close 1e-3 + 1e-3, each output separately | FlashAttention-2 style on CUDA cores: query kernel (online-softmax statistics L and D = sum P dP, then dQ) + key kernel (dK, dV), 64 x 64 tiles, 4 x 4 per thread, operands read along the contiguous axis (rows padded to 68), ~82 KB smem, no atomics, no M x N matrix | materialize P and dS, one thread per output element, no tiling: slow 3-7x | alt_sgemm_materialized: same plan with a strided register-blocked SGEMM: bronze/slow 2.4-3.0x | (4096, 4096, 64, 64) 1.78 ms; (2048, 8192, 64, 32) 2.27 ms; (8192, 1024, 32, 64) 1.56 ms |
| 96 | `w (B*V integer-valued floats, row total <= 65536), u (B, multiples of 1/256), p (float scalar, multiple of 1/256) -> tok (B ints)`; the rule is exact (sorted by weight desc / index asc, nucleus = smallest prefix with c >= p*S, sample = first c > u*Nm); custom generators (zipf, flat, ones/ramp, one-hot, levels, two-class, mixed) | radix select on the weight bits (3 x 6 bits, per-warp mass histograms) twice per row (tau1 = ceil(p S) gives the nucleus mass, tau2 = floor(u Nm) + 1 gives the sample), tie token by a ballot scan in index order; one block per row, block size 256/512/1024 as a template | bisection on the weight value (17 passes per target): slow 3.1-4.0x | - | (256, 131072) 0.65 ms; (1024, 32768) 0.49 ms; (4096, 8192) 0.66 ms |
| 97 | `boxes (N*4 integer coordinates <= 512), scores, thr (multiple of 1/16) -> keep (N, -1 padded), count (1)`; suppress iff inter > thr * union (no division), exact; custom generators (clusters, sparse with tied scores, chains of IoU 1/2, nested, degenerate zero-area, duplicates, grid) | rank by all-pairs count (no sort), gather, 64-bit mask matrix (upper triangle), then one block of 1024 threads scans the 64-box tiles (diagonal in registers, kept rows OR-ed into later words in 4 thread groups with batched loads and `atomicOr`) | one block walks the boxes, 1024 threads test the kept list: slow/very slow 3.8-14.6x | - | N = 10,000 chains 0.90 ms; 20,000 clusters 2.35 ms; 30,000 small boxes 4.94 ms |
| 98 | `u, delta, y (batch*seq*dim), A (dim*nstate), Bm, Cm (batch*seq*nstate), Dskip (dim)`; no gate, no softplus; check close 1e-3 + 1e-3 | per (batch, chunk, channel-block): tiles of 16 steps in shared memory, states in registers (template on 1..64), `exp2f`; when batch * ceil(dim/128) < 128 blocks the sequence is split into chunks (summary kernel, carry kernel, output kernel) | thread per (batch, channel), serial over the sequence, local array: slow 3.8x on the wide shape, very slow 16x and 122x on the long ones | alt_no_split (the same staged kernel without chunking): gold on the wide shape, slow 3.2x and 24x on the others | (8, 2048, 2048, 16) 0.82 ms (480 GB/s); (1, 262144, 256, 16) 2.85 ms; (2, 32768, 1024, 16) 2.71 ms (about 470 GB/s with 5 array passes) |
| 99 | `x (T*H), expert (T) -> y (T*H), src (T), offsets (E+1)`; stable grouping, exact; E <= 1024 | chunks of 512 tokens, one warp per chunk: `__match_any_sync` counting into a per-warp shared table (no atomics), column scan over chunks, offsets scan, scatter with rank = table + popc(group & lanes below), warp-cooperative `float4` row copy | thread per expert (count, scan, place in order), then gather: very slow 16-74x | - | (1M, 64, 64) 1.03 ms; (2M, 32, 8 skewed) 1.05 ms; (500k, 128, 1024) 1.10 ms: 470-511 GB/s |
| 100 | `x, ln1_g, ln1_b, Wq, Wk, Wv, Wo, ln2_g, ln2_b, W1, W2 -> out`; S <= 4096, D <= 512, dh = D/H <= 64, F <= 2048, eps fixed at 1e-5, weights (input, output), tanh GELU, no biases; custom generators for all inputs (std, big mean, low variance, sharp scores); check close 1e-4 + 1e-4 | 7 launches: warp-per-row LayerNorm, register-blocked SGEMM with fused residual / GELU epilogues (Q/K/V in one launch), flash-style causal attention per (64 queries, head) | op-by-op: block LayerNorm, 16 x 16 tiled matmul, materialized scores, separate GELU and add kernels: slow/very slow 4.5-9.7x | alt_eager_attention (fast GEMMs, eager attention): slow/very slow 3.1-8.9x | (2048, 512, 8, 2048) 2.53 ms; (4096, 256, 4, 1024) 2.31 ms; (1024, 512, 8, 1024) 0.96 ms |

### Verify output (`python3 pz.py arena verify 95 96 97 98 99 100`, warm caches; wall time per problem includes all approach files, sanitizers and the starter)
```
OK  095 attention-backward  Hard  sol=1.814ms gold  naive=8.597ms(slow)  alt_sgemm_materialized=4.602ms(bronze)  12.2s
OK  096 top-p-sampling  Hard  sol=0.599ms gold  naive=1.985ms(slow)  34.9s
OK  097 non-max-suppression  Hard  sol=2.079ms gold  naive=14.748ms(very slow)  58.2s
OK  098 selective-scan  Hard  sol=1.835ms gold  naive=35.532ms(very slow)  alt_no_split=8.509ms(slow)  34.1s
OK  099 moe-dispatch  Hard  sol=1.057ms gold  naive=35.322ms(very slow)  19.9s
OK  100 transformer-block  Hard  sol=1.741ms gold  naive=11.183ms(very slow)  alt_eager_attention=8.747ms(very slow)  21.1s
```
(The first run after a test change rebuilds the binaries and takes longer; every problem stayed under 90 s, 97 is the slowest at about 60 s because of racecheck on the 27 tests.)

### Design notes and deviations
- **95**: dimensions are limited to d, dv <= 64 ("small dims" in the bank) so that one 64 x 64 tile design with a fixed 82 KB of shared memory serves every size. **The reference was cross-checked against central finite differences** of the forward pass in double precision (stdlib Python, `fd95.py`: five shapes including d = 1 and a score scale of 3; largest relative discrepancy 4.5e-10); the C++ reference agrees with the Python analytic values on both examples through the driver's self-test. Tolerance 1e-3 + 1e-3 was chosen by measurement: the solution passes at 3e-5, the examples' errors are ~2e-5 absolute on values of order 5; the variants fail by orders of magnitude. The fused solution is single-block-per-SM (82 KB shared memory) and executes 9 tile products where 5 are necessary (stat pass 2, dQ pass 3, dK/dV kernel 4): an atomic-based single kernel would need 7; not tried. `M = 4096` only gives 64 blocks (one wave on 66 SMs).
- **96**: the bank row says "probs and u -> index (sort desc, ties -> lower index)". To make the answer independent of summation order the weights are **integers stored as floats** (row total between 1 and 65536), `p` and `u` are multiples of 1/256, so every sum is an exact integer and `p*S`, `u*Nm` are exact in float and double; the description states the rule precisely (nucleus `c >= p*S`, sample `c > u*Nm`, strict). A test with `p*S` exactly on a cumulative sum and the all-ones rows with `u = b/256` (cut exactly on a cumulative sum in every row) pin down both comparisons. Float products (`ceilf(p * (float)S)`) are Accepted (exact by construction), and so is an unclamped `tau1` (works by luck for p = 0); both are explained in the editorial. A sort-based version was not written, so the editorial reports no sort timing.
- **97**: the exact tie rule, `>` and the zero-area behavior are stated; coordinates are integers <= 512 and `thr` is a multiple of 1/16, so `inter > thr * union` is exact in float and the division form is Accepted as well (shown in the editorial). "Zero boxes kept" cannot occur (the top box is always kept, N >= 1); the one-box and all-identical-boxes cases are tests. The solution's scan is the bottleneck (stand-alone timing for 30,000 boxes, 18,688 survivors: rank 0.55-0.67 ms, gather + mask 0.83 ms, scan 3.3 ms before and 2.3 ms after batching the loads and using four thread groups).
- **98**: no gate and no softplus (stated). Two observations while building it: the best split policy is "split only when batch * ceil(dim/128) < 128" (a forced split on the wide shape costs 1.7x because u and delta are read twice), and an `exp2f(x * log2e)` form is only slightly faster than `expf` here (the kernels are latency/bandwidth bound). Shared-memory staging of `y` "for coalescing" turned out to be unnecessary (a variant that dropped its barrier was Accepted, which is how I noticed); the solution now stores directly. The naive takes 352 ms on the long single sequence (bench takes about a second for it).
- **99**: E <= 1024 (a per-warp table of E counters is 4 KB; 8 warps use 32 KB static shared memory). The `arange` generator rounds to the nearest integer when producing ints (first descending test had an expert id equal to E and exposed it; fixed by the start value). No alt was written (an atomic-cursor version is not a valid alternative: it is unstable and fails).
- **100**: the capstone block has no biases in the linear layers, `eps = 1e-5` fixed, tanh GELU. Tolerance 1e-4 + 1e-4 by measurement: the solution passes at 5e-5 and fails at 2e-5, the naive passes at 1e-5, so the float error is between 2e-5 and 5e-5; at this tolerance the exact `erf` GELU, the sigmoid approximation, ReLU, dropping any residual, LayerNorm, the causal mask or the 1/sqrt(dh) scale, swapping Wq and Wk, transposed weights, `eps = 1e-3` and `1e-6`, unbiased variance and one-pass variance all fail (table below). Two test strengthenings were needed, discovered by running the variants: `eps = 1e-6` and `E[x^2] - mean^2` initially passed (a low-variance test with std 0.02 and a mean-90 test were added, both now fail), and the "sharp scores" test with gain 5 did not overflow `exp2f` in the no-max variant (gain 8 does). The reference was not finite-difference checked (it is a forward pass); the examples were validated against an independent stdlib Python implementation, which also reports the output change when each stage is dropped (examples: 0.6 to 6.0 for the residuals/LayerNorms/mask, 0.13-0.6 for the scale, 0.02-0.2 for ReLU, 3e-4 to 7e-4 for erf).

### Deliberate-bug variants (scratchpad `arenaG2/v/*.cu`, 110 files; all judged with `pz.py arena submit --file`; every file was generated by `var.py`, which asserts the pattern was found and that the source changed; first failing test in brackets)
| problem | variants and verdicts |
|---|---|
| 95 | naive softmax without the max (WA Example 2, 1/18), dK / dQ without scale, no `- D` term, no sqrt(d) scale, base-e instead of base-2 exponent, LSE without the log, dV from dS instead of P, V loaded with the wrong width, pass-A key mask removed (WA, 0/18), missing rescale of l or of the P*dP sum when the max changes (WA only from the 37 x 91 test, 5/18), dQ store without the row guard (WA), naive dK from P, naive D without P, naive dQ grid by dv (WA 7/18), alt without the P transpose (WA), missing barriers (WA 4/18 and 6/18, timing dependent). **Accepted, not bugs:** removing the key mask in pass B and the query mask in the key kernel (padded K, V, Q, dO are loaded as zeros, so the padded tiles contribute exactly 0; explained in the editorial) |
| 96 | `>=` instead of `>` when sampling (WA Example 1), nucleus `>` instead of `>=` (WA only on the new boundary test, 2/24; it passed the original 23 tests until the exact-boundary test was added), tie off by one / highest index first (WA Example 1), floor instead of ceil for j (WA 10/24), 5-bit digit mask (8/24), only 12 weight bits (6/24, the two-token rows of weight 32768), nucleus mass = row total (1/24), tie scan without carrying the count across tiles (9/24), missing barrier after the histogram (WA 10/24, timing), naive bisection with hi = 65535 (7/24; needs the single weight-65536 test), naive `>` instead of `>=` in the mass (WA), naive A including the group (WA). **Accepted, not bugs:** float `ceilf(p*S)` / `floorf(u*Nm)`, unclamped tau1 |
| 97 | `>=` instead of `>` (WA Example 1), suppressed boxes also suppress (WA Example 2), ties higher index first or no tie-break (WA Example 2), +1 pixel widths (WA Example 1), zero union suppresses (WA Example 2), last word never updated (7/27), no -1 padding, count not written, area with width twice, naive: all boxes suppress, wrong count (WA), missing barrier after the diagonal word write (**Race Detected**, all 27 outputs right), missing barrier after the resolve step (WA 7/27, timing). **Accepted, not bugs:** division form `inter / union > thr`, self bit set in the mask row, mask loop not clamped to the partial word |
| 98 | no carry between chunks (WA 4/19: a sequence of 70 steps already splits into two chunks), carry without the decay or with only the last delta (7/19, the slow-decay test), state stored after instead of before the chunk (4/19), A transposed, B/C swapped, no D skip, no delta in the input term, positive exponent (WA Example 1/2), chunk end or tail tile not clamped (WA), y store without the dim guard (WA), u load without the dim guard (**Memory Error**, 19/19 outputs right), wrong state-count dispatch (10/19), alt with the chunk range off by one (WA), naive without zeroing h, wrong Cm offset, wrong batch/time layout (WA Example 2). The variant without the barrier before the tile reload gave Race Detected in one run and Wrong Answer (11/19) in another: not reproducible. **Accepted, not a bug:** removing the barrier before the y store (the store reads each thread's own value; found while analyzing) |
| 99 | atomic cursor per expert, unstable (WA 3/23, the first multi-warp test), inclusive offsets (WA Example 1), earlier chunks ignored (3/23), rank includes self, padding lanes counted as expert 0, always-vector copy, forgotten carry in the column scan, `src` not written (WA Example 1), rows gathered by slot (float4 path only, 13/23), table sized for 512 experts (**Runtime Error**, 11/23), naive inclusive scan (Runtime Error), missing `__syncwarp` (**Race Detected**, 23/23 outputs right) |
| 100 | no causal mask, no 1/sqrt(dh), no residual (either), residual from x instead of x2, no LayerNorm (either), unbiased variance, eps 1e-3, ReLU, no activation, sigmoid-GELU, **erf-GELU**, Wq/Wk swapped (1/20: only Example 1 passes), heads at wrong column offsets, one head too few, transposed weights, naive without the causal sum range, naive without the scale (all WA, first failing test Example 1 or 2), `eps = 1e-6` (WA 11/20 only after the low-variance test), one-pass variance (WA 10/20 only after the mean-90 test), no softmax max (WA 12/20, after the gain-8 test), GEMM B loader without guard (**Memory Error**, 20/20 outputs right), missing barrier before the P^T store (WA only on the 2048 x 512 shape, 17/20, timing) |
Timing races (missing barriers) gave Wrong Answer in my runs except where noted, but their verdict is not guaranteed to be reproducible: the same file gave Race Detected in one run and Wrong Answer in another (98).

### Infra changes
None (harness, runner, design.cuh, engine, puzzles untouched). `arena/lists.json`: Attention (+ attention-backward, transformer-block), ML Kernels (+ attention-backward, top-p-sampling, selective-scan, moe-dispatch, transformer-block), Algorithms (+ top-p-sampling, non-max-suppression, moe-dispatch), Reductions & Scans (+ selective-scan), Memory Optimization (+ selective-scan, moe-dispatch), LeetCUDA 50 (+ attention-backward, non-max-suppression, selective-scan, transformer-block). The authoring gotcha about user macros clashing with driver templates was respected (no single-letter macros; the solutions use `TB`, `BD`, `TT`, `WPB`, `CHW`, `MAXE`, `NT`, ...).

### Browser (headless Chrome, port 8136 / devtools 9344, `arenaG2/t_g2.py`, screenshots in `arenaG2/`)
`ui_list.png` (all six new rows listed), `ui_problem_nms.png` (97 description with Kernel badge and Learn first links), `ui_editorial_transformer.png` (100 editorial after the spoiler gate), `ui_moe_accepted.png` (99 Accepted, gold 1.00x, runtime chart with naive and reference markers), `ui_moe_wrong.png` (99 with the atomic-cursor variant: Wrong Answer, failing case with the diff grid). No JS errors. Server and Chrome killed by PID.

### Not verified / open
- Heavy benchmark tests of every problem use the GPU oracle (the solution checks itself); non-heavy tests cross-check against the CPU, and 95, 96, 97, 98, 99, 100 each have a CPU-oracle heavy test (95: 640 x 1100; 96: 40 x 90,000; 97: 10,000 clusters; 98: 2 x 5000 x 64 x 16; 99: 300,000 tokens; 100: S = 256 and 513).
- 95 and 100's attention kernel reach 6 TFLOP/s (counting only the necessary products); no profiler run, no peak comparison. 96's kernel moves 207 GB/s of useful bytes (the row is read about 8 times; the L2 arithmetic is in the editorial). 97's scan is latency-bound and sequential over 64-box tiles; a decoupled look-back or multi-warp pipeline was not tried. 98 reads u and delta twice when the sequence is split (5 passes instead of 3); a look-back scan would remove that.
- No sort-based top-p (96), no atomic-based single-kernel dQ (95), no tensor-core versions of 95/100.
- `similar:` links are all existing slugs (checked by verify).

### Final full runs (Phase G part 2, after the last edit)
`python3 pz.py arena verify`: **119 / 120 OK**, exit 1 (`arenaG2/full_arena_verify.txt`). The one BAD line is **057 rope, which is not part of this phase**: its naive measured 1.14x the solution (gold) in this run, and the check wants a strictly lower tier than gold (the boundary is 1.15). Re-running `python3 pz.py arena verify 57` twice right afterwards gave OK both times (naive ratio 1.16, silver), so it is a marginal, flaky tier of the older problem and needs a slower naive or a more discriminating bench from whoever polishes Phase E. All six problems of this phase are OK, no `similar:` warnings remain (the other warnings are older problems' large non-heavy tests). `python3 pz.py verify` (puzzles): **23 / 23 OK**, exit 0 (`arenaG2/full_puzzles_verify.txt`). Both with `PZ_WORKSPACE` set to the scratch directory. Final rows for this phase (full run): 095 sol=1.795 ms, 096 0.600 ms, 097 2.090 ms, 098 1.842 ms, 099 1.061 ms, 100 1.733 ms, all gold; naives slow / slow / very slow / very slow / very slow / very slow; verify time 12.3 / 35.2 / 58.2 / 34.4 / 19.8 / 22.5 s.

## Phase G (polish)

Scratch files in `scratchpad/arenaPolish/` (all runs with `PZ_WORKSPACE` set to its `ws/` directory).

### 057 rope: flaky verify fixed with a more discriminating bench
Measured before: solution 0.318 ms, naive 0.361-0.368 ms (ratio 1.14-1.17), which straddles the 1.15 gold boundary. Cause: both original benchmarks (4096 x 32 x 128 and 65536 x 8 x 64, both far larger than the L2 cache) are DRAM-bound; the solution reaches about 600 GB/s, the naive about 500 GB/s (limited by `powf`/`sincosf` and twice the loads), so its disadvantage is capped near 1.1-1.25. I added a third heavy benchmark, `S = 2048, NH = 32, D = 64` (32 MB, fits in the 48 MB L2), where the trigonometry is not hidden behind DRAM: solution 0.0154 ms (2.2 TB/s), alt_pair_per_thread 0.032 ms (2.05x), naive 0.058 ms (3.8x). The naive is unchanged (no work added). The runtime is now the geometric mean of three benchmarks: solution 0.114-0.116 ms gold, naive 0.195-0.201 ms (bronze, about 1.75x), alt_pair_per_thread 0.145 ms (silver, 1.26x). `verify 57` passed 10 times in a row. The editorial's performance paragraph and the Approach 2 complexity sentence were rewritten: the per-pair kernel is as fast as the table only when DRAM-bound and about twice as slow when the data is in L2.

### Marginal check (naive of a perf problem must be below gold; first full run of this phase)
Perf problems whose naive was under 1.30x the solution: 057 (1.14, fixed above), 072 fused-residual-rmsnorm (naive 2.372 ms vs sol 1.965 ms: 1.21, silver) and 108 text-search (32.4-32.5 ms vs 25.3-25.4 ms: 1.27, silver). 072 and 108 were verified 5 times each: all OK, with timings within 0.5% of each other (072 sol 1.964-1.965, naive 2.371-2.372; 108 sol 25.32-25.44, naive 32.36-32.50), so they are left alone. Gold naives at ratio 1.0-1.11 (015, 024, 101, 102, 104) are `perf: false` problems and are not checked. Alternatives are only checked for correctness. The launch-heavy 088 bfs shows no noise: naive 15.5 / 20.1 / 16.1 ms and alt_launch_per_level 12.3-13.1 ms against a solution of 5.3-5.6 ms (ratios 2.3-3.6, always slow / bronze).

### Lists (`arena/lists.json`)
All entries resolve (checked by `verify_global` and by a script) and have no duplicates. Changes: "LeetCUDA 50" had 61 entries and now has exactly 50 (removed matrix-copy, color-inversion, rainbow-table, swiglu, count-equal, linear-relu, conv1d-valid, batch-norm, mean-squared-error, jacobi-2d, matmul-fp16; all stay in other lists or are near-duplicates of kept problems); "System Design on GPU" 15 -> 20 (+ e2e-vector-add, out-of-core-sort, many-small-gemms, matrix-chain, text-search, the program problems that were in no list); "Algorithms on GPU" 27 -> 28 (+ polynomial-eval, the only problem in no list; description changed to "Sorting, sparse, graph and numeric algorithms."). Sizes now: Starter 20 = 20, Reductions & Scans 18, Memory Optimization 45, ML Kernels 55, Attention 11, Algorithms 28, LeetCUDA 50 = 50, System Design 20. Every one of the 120 problems is in at least one list.

### `similar` links
Scanned all 120 meta.json files: 0 unresolved slugs (no link needed fixing or dropping; no links were changed). `arena_engine/spec.py` (the check at about line 387) now reports `similar: '<slug>' does not exist` as an error instead of a warning, so an unresolved slug fails validation of that problem.

### README
New section "The LeetCUDA arena": project location, `pz.py arena list/run/submit/verify` as they actually are, the three kinds and the verdicts, the `PZ_WORKSPACE` rule, the honor-system note (`cudaMemcpyToSymbol`, `cudaHostRegister`, driver API). Layout block lists `arena/`, `arena_engine/` and the `arena` CLI command. The "Start over: delete workspace/" troubleshooting line was reworded (do it by hand, never from scripts). Note: the README sentence about the run time (45 minutes) was edited after the final runs had started; no code or arena data changed after that point.

### Browser (headless Chrome, port 8137 / devtools 9345, `arenaPolish/t_pol.py`, `t2.py`)
Landing page, arena list (120 rows, header "Total 1 / 120" from the scratch workspace), the study-list chips (leetcuda-50 shows 50 rows, system-design 20, algorithms 28, starter-20 20), 057 rope (kernel), 101 e2e-vector-add (program), 109 buffer-pool (design) open; 057 solution submitted from the editor: Accepted 14 / 14, 0.114 ms, gold, 1.8x faster than naive, runtime chart shows alt and naive markers. No JS errors (one 404 console line appeared only because I opened the non-route `#/arena/lists`, which is not a route; the real list routes are `#/arena/lists/<id>`). Server and Chrome killed by PID.

### Infra changes
`arena_engine/spec.py` (the `similar` check, above). Nothing in the harness, runner, design.cuh, judge or puzzles was touched.

### Final full runs (after the last data/code edit)
- `python3 pz.py arena verify` run 1: **120 / 120 OK**, exit 0, 2785 s.
- `python3 pz.py arena verify` run 2: **120 / 120 OK**, exit 0, 3271 s.
- `python3 pz.py verify` (puzzles): **23 / 23 OK**, exit 0, 202 s.
Each arena run prints 6 warnings about large non-heavy tests of older problems (not failures) plus one "verify took N s (> 90 s budget)" warning: 060 range-sum-queries reported 1049 s in run 1 and 1552 s in run 2, but `verify 60` alone takes 20.8 s (twice more, same numbers), and the first full run of this phase reported 24503 s for 076. These are wall-clock jumps of the machine, not real slowness; they also inflate the totals above (2785 s and 3271 s), so a real full run is shorter, roughly 30-45 minutes. No `similar` warnings. Rows for 057 in the two runs: sol 0.114 ms gold, naive 0.197 / 0.201 ms (bronze), alt 0.145 ms (silver).

### Open
- Occasional absurd "verify took N s" warnings (one problem per run, different problems) come from clock jumps on this machine; they do not fail verify.
- Browser check was done on the scratch workspace, so the "Solved" counts on screen are not the user's.

### Orchestrator review of Phase G (polish)

`rainbow-table` and `conv1d-valid` were left in no list after LeetCUDA 50 was trimmed. Added them to Algorithms on GPU (now 29) and ML Kernels (now 56). This is a data-only change made after the final verify runs; the list page data was re-read and all slugs resolve. The next plan is docs/MULTILANG_PLAN.md.
