# LeetCUDA: Implementation Plan

**Audience:** the engineers (Sonnet 5.5 subagents) building the second half of this platform, one phase at a time.
**Read first:** `docs/IMPLEMENTATION_PLAN.md` and `docs/PROGRESS.md` describe the existing **CUDA Puzzles** track. It is finished and verified, and it is the foundation you build on.

## 0. What we're building

The platform gets two tracks behind one landing page:

| Track | Purpose | Status |
|---|---|---|
| **CUDA Puzzles** (Learn) | 23 guided puzzles with lessons and a harness-chosen launch config | done |
| **LeetCUDA** (Practice) | A LeetCode-style bank of ~120 problems (Easy/Medium/Hard) of three kinds: Kernel, Program and Design (§11). You write `solve()` and choose everything yourself. There's a problem list, filters, Run vs Submit, verdicts, submission history, an editorial, and multiple solution approaches. | **this plan** |

The intended journey: you learn the concepts in Puzzles, then get really good in LeetCUDA. Problems link back to the puzzles that teach their prerequisites ("Learn first"), and puzzles link forward to practice problems.

**Future-proofing (important):** after this plan, the owner will add **Triton** (and maybe Apple Metal) as selectable *languages* inside LeetCUDA, and LeetCUDA will probably be **renamed** to something language-neutral. Therefore:
- Directory, module, and API names use the neutral word **`arena`**, never `leetcuda`. The display names live in exactly one place: `web/config.js` (§6.1).
- Everything language-specific sits behind a language registry (§3.6), and problem code files sit in a per-language subfolder (`cuda/`).
- The test specification in `meta.json` must stay language-neutral (§3.2).

The separate "Triton Puzzles" track is **not** part of this plan.

## 1. Ground rules (same as before, plus lessons learned)

- **Original content only.** The topic list (§7) was inspired by the public LeetGPU challenge list (github.com/AlphaGPU/leetgpu-challenges) and by classic GPU algorithms. Write every statement, editorial, test, and solution yourself. Do not fetch or copy LeetGPU's text or code. Problems inspired by a LeetGPU topic get `"inspired_by": "LeetGPU"` in meta.json, and the README acknowledges it.
- **Stdlib Python + CUDA toolkit only.** No pip, no Node, no frontend build step. Reuse the existing code: `checker/harness.cuh`, `checker/runner.py` helpers, the `web/` modules (markdown renderer, editor adapter, diff grids).
- **Never weaken a test to make a reference pass.** Verify as you go, never in one big batch at the end. Report honestly, including anything unverified.
- **Lessons from the Puzzles build (apply them):**
  - This GPU (RTX 4070 Ti SUPER, sm_89, 66 SMs, **48 MB L2**, ~672 GB/s) has a big L1/L2. Benchmark working sets for memory-bound problems **must exceed 48 MB**, or the timings measure L2.
  - nvcc auto-aggregates some atomics (`atomicAdd(ptr, 1)` patterns) and Ada's L1 makes naive kernels competitive. **Measure; don't assume** a naive version is slow.
  - Test data must actually catch the bug class. Zero-mean data once let a missing grid-stride loop pass. Each problem needs edge cases: size 1, sizes that aren't multiples of 32/256/block size, non-square shapes, extreme values (large magnitudes for softmax-like ops, all-negative inputs, duplicates or ties).
  - Undefined behaviour that happens to work on sm_89 must be described honestly ("undefined; may appear to work").
  - `compute-sanitizer racecheck` is slow, so keep non-heavy tests small. Mark big tests `heavy`.
  - Never use `pkill -f` (it can match your own shell). Kill processes by PID. Delete `workspace/` after manual runs.
  - Headless Chrome is installed. A DevTools driver lives at `/tmp/claude-0/-root-Cuda-Code/12b88584-4c28-4d6e-903b-6c97cb27ac0b/scratchpad/cdp.py`, with example scripts in `phase4/`, `phase5/`, `phase6/` next to it. Use it for UI checks and screenshots.

## 2. User-facing contract (what a LeetCUDA solver writes)

LeetGPU-style. The user implements a **host** function `solve` that receives **device pointers**. The user chooses the kernels, launch configurations, and any temporary allocations.

```cpp
// starter.cu: problem 1, Vector Addition
#include <cuda_runtime.h>

__global__ void vector_add(const float* A, const float* B, float* C, int N) {
    // TODO
}

// A, B, C are device pointers (already on the GPU). N is the number of elements.
void solve(const float* A, const float* B, float* C, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    vector_add<<<blocks, threads>>>(A, B, C, N);
}
```

Conventions (state them in every description's "Implementation requirements"):
- `solve` has **C++ linkage** (no `extern "C"`). Parameter order: inputs (`const T*`), then outputs (`T*`), then scalars. In-place problems use one `T*` "inout" parameter.
- Only CUDA runtime + device code. Forbidden: thrust, cub, cuBLAS, cuDNN, CUTLASS, cuFFT, cuRAND, libcu++ algorithms (enforced by a rule, §3.4). `cudaMalloc` for scratch space is allowed, and its cost counts toward runtime.
- The driver synchronizes after `solve`, so a final `cudaDeviceSynchronize()` isn't required (but it's harmless).
- Computing on the host via `cudaMemcpy` is against the spirit of the platform. That's an honor system, mentioned once in the description boilerplate.

Starters compile, run, and fail. They contain the kernel stub(s) and a `solve` with a sensible launch already written (Easy) or with `// TODO: launch your kernel(s)` (Medium/Hard).

## 3. Engine (backend)

### 3.1 Layout

```
arena/
  problems/
    001-vector-add/
      meta.json          problem metadata + language-neutral test spec (§3.2)
      description.md     statement (§5.1)
      editorial.md       editorial (§5.2)
      reference.h        CPU reference implementation (+ optional custom generators/checker) (§3.3)
      cuda/
        starter.cu
        solution.cu      the editorial's best approach; also the GPU oracle and the perf baseline
        naive.cu         REQUIRED for Medium/Hard (and any problem with "perf": true)
        alt_<name>.cu    optional extra approaches (shown in Solutions, verified)
  lists.json             study lists (§3.8)
  tags.json              allowed tag taxonomy, with display names
arena_engine/            Python package (stdlib only)
  __init__.py
  spec.py                load/validate meta.json, safe size-expression evaluation, test materialization
  gen_cuda.py            generates the C++ driver for a problem + a set of tests
  languages.py           language registry (§3.6)
  judge.py               run / submit / verify pipeline, verdicts, perf, submissions storage
```
The puzzle checker stays in `checker/`. `arena_engine` imports helpers from `checker/runner.py` (`_run`, `run_sanitizer`, `parse_harness_output`, `perf_tier`, `_hash`, `strip_comments`, etc.) rather than duplicating them. Small refactors of `runner.py` are fine if puzzle behaviour is unchanged. Re-run `python3 pz.py verify` (puzzles) after any change to `runner.py` or `harness.cuh`.

Runtime state: `workspace/arena/<slug>/<lang>.cu` (draft code), `workspace/arena/<slug>/submissions.json`, `workspace/arena/progress.json`. Build artifacts: `build/arena/<slug>/...`. Measured approach timings: `build/arena_perf.json`.

### 3.2 `meta.json` schema (language-neutral)

```jsonc
{
  "id": 1,                                   // stable number, shown as "1. Vector Addition"
  "slug": "vector-add",                      // == directory name without the "001-" prefix
  "title": "Vector Addition",
  "difficulty": "Easy",                      // Easy | Medium | Hard
  "tags": ["elementwise", "memory-bound"],   // must exist in arena/tags.json
  "learn": ["p02_zip", "p06_blocks"],        // puzzle ids that teach the prerequisites (must exist)
  "similar": ["saxpy", "matrix-addition"],   // slugs (must exist once the whole bank is done; verify warns before then)
  "inspired_by": "LeetGPU",                  // optional
  "perf": false,                             // true → naive.cu required and verify checks perf tiers. Medium/Hard default true.
  "hints": ["...", "..."],                   // 2–4, progressively more revealing
  "params": [
    {"name": "A", "type": "float", "role": "in",  "size": "N", "gen": {"kind": "uniform", "lo": -10, "hi": 10}},
    {"name": "B", "type": "float", "role": "in",  "size": "N", "gen": {"kind": "uniform", "lo": -10, "hi": 10}},
    {"name": "C", "type": "float", "role": "out", "size": "N"},
    {"name": "N", "type": "int",   "role": "scalar"}
  ],
  "check": {"mode": "close", "atol": 1e-5, "rtol": 1e-5},   // close | exact | custom
  "tests": [
    {"name": "Example 1", "example": true, "scalars": {"N": 4},
     "data": {"A": [1, 2, 3, 4], "B": [5, 6, 7, 8]}, "expect": {"C": [6, 8, 10, 12]}},
    {"name": "Example 2", "example": true, "scalars": {"N": 3},
     "data": {"A": [1.5, -1, 0], "B": [0.5, 1, 0]}, "expect": {"C": [2, 0, 0]}},
    {"name": "N = 1", "scalars": {"N": 1}},
    {"name": "N = 1,000,003 (not a multiple of the block size)", "scalars": {"N": 1000003}},
    {"name": "N = 25,000,000", "scalars": {"N": 25000000}, "heavy": true,
     "bench": {"bytes": "12*N", "flops": "N"}}
  ],
  "sanitizers": ["memcheck"],                // default ["memcheck"]; add "racecheck" when the intended solution uses shared memory
  "timeout_s": 30                            // optional, whole-run timeout (default 30)
}
```

Field semantics (implement exactly; document them in `arena_engine/spec.py`'s docstring):
- **type**: `float`, `double`, `int`, `unsigned int`, `int8_t`, `uint8_t`, `int64_t`, `half` (CUDA `__half`). Pointer params get `const T*` for `in` and `T*` for `out`/`inout`. **role**: `in | out | inout | scalar`.
- **size / shape**: an arithmetic expression over scalar names (`"N"`, `"M*N"`, `"(N+1)/2"`, `"max(N,1)"`). Evaluate it safely with `ast`: only names, numbers, `+ - * // / %`, parentheses, `min`, `max`. An optional `"shape": ["M", "N"]` controls how diffs are displayed (2D grid). If no shape is given, display is 1D.
- **gen** (input generators): `uniform{lo,hi}`, `normal{mean,std}`, `randint{lo,hi}` (inclusive), `arange{start,step}`, `const{value}`, `permutation` (0..n-1 shuffled), `sorted_uniform{lo,hi}`, `choice{values:[...]}`, `custom{name}` (calls `gen_<name>(...)` from reference.h; use it only for structured inputs like CSR matrices, graphs, and paged-attention block tables). A test may override any param's generator with `"gen": {"A": {...}}`, or give literal values in `"data"`. The seed is deterministic per (problem id, test index, param index).
- **Scalars of type float** are allowed in `"scalars"` (e.g., `"alpha": 0.5`).
- **expect** (examples only): hand-written expected outputs. The driver checks them against the CPU reference, so they are a self-test of `reference.h`. The UI renders examples from meta, never from description.md.
- **check.mode**: `close` uses `|got-exp| ≤ atol + rtol·|exp|` per element. `exact` uses bitwise/integer equality. `custom` calls `check_<outname>(const Case& c, std::string& msg)` from reference.h, for outputs whose order doesn't matter, tie-breaking, "any valid answer", etc. Per-output overrides are allowed: `"check": {"C": {...}, "count": {"mode": "exact"}}`.
- **oracle**: per test, `"oracle": "cpu"` (default) or `"gpu"`. `gpu` computes the expected values with `cuda/solution.cu` compiled into `namespace ref`. Use it only for heavy tests where the CPU reference would take more than ~3 s. Verify checks that the GPU oracle matches the CPU reference on every non-heavy test.
- **bench**: `bytes`/`flops` are expressions that give GB/s and GFLOP/s. Only `heavy` tests may bench. Benchmarking re-invokes `solve` repeatedly. For `inout` problems set `"bench_inout_ok": true` only if repeated application keeps the timing representative. Otherwise restore the buffer with a device-to-device copy *outside* the timed region (the driver supports this: implement it).
- Test order: examples first, then small and edge cases, then heavy tests.

### 3.3 `reference.h`

```cpp
// CPU reference: same parameter order as solve(), host pointers.
// Use double accumulation where it improves accuracy.
inline void reference(const float* A, const float* B, float* C, int N) {
    for (int i = 0; i < N; ++i) C[i] = A[i] + B[i];
}
// Optional custom checker (check.mode == "custom"): return true if ok, else set msg.
// `Case` is generated by the driver: one std::vector<T> per array param (inputs, plus
// <name>_exp / <name>_got for outputs) and one field per scalar.
// inline bool check_C(const Case& c, std::string& msg) { ... }
// Optional custom generator (gen.kind == "custom"): fills arrays and may set derived scalars.
// inline void gen_csr(Case& c, std::mt19937& rng) { ... }
```
It must be deterministic and single-threaded. Keep each CPU reference run on non-heavy tests under ~1 s.

### 3.4 Driver generation (`gen_cuda.py`)

The generator writes `build/arena/<slug>/<tag>/driver.cu`:
```cpp
#include "harness.cuh"
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>
#include <cfloat>
#include <climits>
#include <cmath>
#include <string>
struct Case { /* generated fields */ };
#include "reference.h"              // CPU reference (-I problem dir)
#include "user_kernel.cu"           // user code (-I build dir)
namespace ref {
#include "oracle.cu"                // copy of cuda/solution.cu; included only if a test uses the gpu oracle
}
// one pz::add_test per test: materialize the Case → upload → solve(...) → pz::sync → compute expected
// (cpu or ref::solve) → compare each output with expect_close/expect_equal/custom → check_guards
// → show small inputs → optional bench
int main(int argc, char** argv) { ...; return pz::run_all(argc, argv); }
```
Requirements:
- Harness extensions (backwards compatible; puzzles must still verify):
  - `add_test(..., heavy, example)` (a new optional flag) and argv `--examples` (run only example tests).
  - `--stop-on-fail` (stop after the first failing test and emit `{"type":"stopped"}`).
  - `pz::show` for array inputs: display at most 64 elements but report the full length.
- Custom tests (the UI's "Run with custom input"): the judge accepts `custom_tests` (the same shape as example tests but without `expect`), validates sizes (≤ 1,000,000 elements per array; scalars must make sizes consistent), and generates a driver containing only those tests. Expected values come from the CPU reference.
- **Rules** (static, on comment-stripped user source): forbid `#include` of thrust/cub/cublas/cudnn/cutlass/cufft/curand/`cuda/std`. A violation gives the verdict **Compile Error** with a clear message, without invoking nvcc.
- The build cache is keyed by the hash of (driver source, user code, harness, reference.h, oracle) and reused as in the puzzle runner.
- Compiler diagnostics refer to the user file as `your_code.cu` (same as puzzles), so editor line marking works.

### 3.5 Judge (`judge.py`): Run vs Submit, verdicts

**Run** (fast feedback): example tests (or custom tests) only, no sanitizer, no perf. Each case returns pass/fail with its input, expected, and actual (small arrays in full; large ones truncated with the length shown).

**Submit**: all tests in order, with `--stop-on-fail`. Then, if every test passed:
1. sanitizers on the non-heavy tests (`--sanitize`): memcheck always, plus racecheck when listed in meta (60 s cap; a racecheck timeout is reported as a warning, not a verdict);
2. perf: every bench, compared with `cuda/solution.cu` measured on this GPU (cached exactly like puzzles' `reference_perf`, keyed by GPU + source hash). Also measure `naive.cu` (cached) so the UI can place you on a runtime chart.

**Verdicts**, checked in this precedence order:

| Verdict | Meaning |
|---|---|
| Compile Error | nvcc failed, or a forbidden include |
| Runtime Error | CUDA error or crash |
| Wrong Answer | Output mismatch. Report "k / n testcases passed" plus the failing case. |
| Time Limit Exceeded | Whole-run timeout |
| Memory Error | Memcheck found errors even though the outputs were right |
| Race Detected | Racecheck hazards |
| **Accepted** | Report runtime (geometric mean of the bench medians in ms), tier vs reference (gold/silver/bronze/slow as in puzzles), ratio vs reference, and ratio vs naive. |

The failing-case payload includes the test name, scalars, truncated inputs, and the full check object (diff grid data) from the harness.

**Submissions** are appended to `workspace/arena/<slug>/submissions.json`: id, timestamp, language, verdict, passed/total, runtime_ms, tier, ratios, code. `progress.json` stores per problem: status (`solved` | `attempted`), best runtime, best tier, and last submission time.

### 3.6 Language registry (`languages.py`)

```python
LANGUAGES = {
  "cuda": {"name": "CUDA C++", "ext": "cu", "editor_mode": "text/x-c++src",
           "build": build_cuda,   # (problem, code, tests, tag) -> {ok, log, diagnostics, artifact}
           "run": run_cuda},      # (artifact, args, timeout) -> raw harness stdout
}
```
A problem supports a language when `arena/problems/<dir>/<lang>/starter.*` exists. Every API takes `lang`. The UI language dropdown lists the languages the problem supports. Don't add Triton now, but make sure adding it later only means adding a registry entry and per-problem files. Keep the judge's verdict, perf, and submission logic language-agnostic: it consumes harness-protocol events, whatever produced them.

### 3.7 API (add to `server.py`)

```
GET  /api/arena/problems                       list: id, slug, title, difficulty, tags, learn, languages, status, best runtime/tier
GET  /api/arena/problem/<slug>                 meta (incl. examples, hints, similar w/ titles, learn w/ puzzle titles),
                                               description.md, languages, starters, saved code per language
GET  /api/arena/problem/<slug>/editorial       editorial.md + approach files {filename: code} + cached approach timings
POST /api/arena/problem/<slug>/benchmark       measure all approaches on this GPU (no submission recorded) → timings
POST /api/arena/problem/<slug>/save            {lang, code}
POST /api/arena/problem/<slug>/reset           {lang} → starter
POST /api/arena/problem/<slug>/run             {lang, code, custom_tests?}
POST /api/arena/problem/<slug>/submit          {lang, code}
GET  /api/arena/problem/<slug>/submissions     list without code
GET  /api/arena/problem/<slug>/submission/<id> full submission incl. code
GET  /api/arena/lists                          study lists with per-problem status
GET  /api/arena/stats                          solved counts by difficulty, totals, recent submissions (last 20 across problems)
GET  /api/puzzles                              (existing) — ADD per puzzle "practice": [{slug,title,difficulty}] (reverse index of meta.learn)
```

### 3.8 Study lists (`arena/lists.json`)

Curated ordered lists: **"Starter 20"** (the first problems to do after finishing Puzzles Chapter 1–2), **"Reductions & Scans"**, **"Memory Optimization"**, **"ML Kernels"**, **"Attention"**, **"Algorithms on GPU"** (sort, graph, FFT), and **"LeetCUDA 50"** (the best overall coverage, mixed difficulty). Fill them in as problems land. Every slug must exist (verify checks this).

### 3.9 CLI (`pz.py arena ...`)

```
python3 pz.py arena list [--difficulty Easy] [--tag reduction]
python3 pz.py arena run <slug|id> [--file f.cu]       examples only
python3 pz.py arena submit <slug|id> [--file f.cu]    full judge, records a submission
python3 pz.py arena verify [slug|id ...] [-v]         maintainers (§8)
```
Without `--file`, the CLI uses `workspace/arena/<slug>/cuda.cu` and creates it from the starter if missing, just like puzzles.

## 4. Frontend

### 4.1 Global

- `web/config.js`: `window.APP = {platform: "GPU Dojo", learnTrack: "CUDA Puzzles", practiceTrack: "LeetCUDA"}`. "GPU Dojo" is a **working title**: the owner will rename later. **Every** UI string naming the platform or a track reads from here.
- A top nav on every page: brand (→ landing), "Puzzles", "LeetCUDA", and the GPU name on the right. Active-tab highlighting.
- Routes: `#/` landing · `#/puzzles` (the current puzzles home) · `#/puzzles/<id>` puzzle page · `#/arena` problem list · `#/arena/<slug>` problem page (with optional `/editorial`, `/solutions`, `/submissions` tab suffixes) · `#/arena/lists/<list>`. **Old links `#/p/<id>` must redirect** to `#/puzzles/<id>`.
- Keep the existing look (dark IDE theme, tokens in style.css), and match its components. Split new JS into files (`arena_list.js`, `arena_problem.js`, `landing.js`); don't grow app.js into a monolith.

### 4.2 Landing (`#/`)
- **Hero:** one line on what the platform is, plus a subline: "Learn the ideas in guided puzzles, then sharpen them on a bank of real GPU problems."
- **Two track cards, side by side.** Each has its name, what it is, a progress meter (puzzles solved/23; problems solved by Easy/Medium/Hard), and a primary button ("Continue": the next unsolved puzzle; or "Start practicing").
- **"Recommended next":** if Chapter 1–2 of puzzles isn't done, the next puzzle. Otherwise the easiest unsolved problem whose `learn` puzzles are all solved (ties broken by id). Show *why* ("You finished Shared Memory, so try 31. Reduction").
- **Recent activity:** the last 5 submissions and puzzle runs.
- **GPU card.**

### 4.3 Problem list (`#/arena`)
- A header with solved stats: three difficulty rings or bars (Easy/Medium/Hard, solved/total) and a total.
- **Study-list chips** (All + each list).
- **Controls:** search (title, id, tag), a difficulty filter, a tag filter (multi-select popover), a status filter (todo/attempted/solved), and a "Pick random" button (random unsolved problem matching the filters).
- **Table:** status icon · `id. Title` · tags (2 shown, +n) · difficulty (Easy green, Medium amber, Hard red) · your best runtime and tier badge. Sort by id (default), difficulty, or title. Keyboard friendly.

### 4.4 Problem page (`#/arena/<slug>`), LeetCode layout
**Left panel tabs: Description | Editorial | Solutions | Submissions**
- **Description:**
  - Title with id, a difficulty pill, a "Topics" chip row (collapsed by default, like LeetCode), and "Learn first: Puzzle 10 · Dot Product" links.
  - The rendered description.md.
  - **Examples rendered from meta**: "Input: N = 4, A = [1, 2, 3, 4], B = …" / "Output: C = […]".
  - The Constraints section (from the description).
  - **Hints** as collapsed accordions ("Hint 1", …).
  - **Similar problems** with difficulty.
- **Editorial:** a spoiler gate (an inline "This walks through the solution. Show editorial?" button, remembered per problem in localStorage). Then the rendered editorial.md. Support a ```` ```include cuda/naive.cu ```` fence that renders that approach file's code (with a "Copy into editor" button behind an inline confirm), and a ```` ```perf-table ```` fence that renders the cached approach timings for this GPU, or a "Measure on my GPU" button that calls `/benchmark`.
- **Solutions:** a card per approach file (naive, solution, alt_*) with a title from the editorial heading map in meta (optional `"approaches": {"naive.cu": "Approach 1: One thread per element", ...}`), code, measured runtime, and tier. This sits behind the same spoiler gate.
- **Submissions:** a table (verdict colour, runtime, tier, language, relative time). Clicking a row shows the code read-only, with "Load into editor" behind an inline confirm.

**Right panel: editor plus console**
- **Toolbar:** a language dropdown (from the problem's languages; only "CUDA C++" for now), Reset (inline confirm), save status, and **Run** (Ctrl/Cmd+') and **Submit** (Ctrl/Cmd+Enter). Autosave the draft per problem+language (`/save`, debounced).
- **Console** (bottom, resizable, collapsible), with two tabs:
  - **Testcase:** "Case 1 / Case 2 / …" pills for the examples. Each case shows editable scalar inputs and arrays (as text, JSON array syntax) and a "+" to add a custom case (cloned from an example) plus "Reset cases". Run uses these cases (`custom_tests` when edited, examples otherwise).
  - **Test Result:**
    - *After Run:* per case, pass/fail, input, expected, output (reuse the diff grid from results.js), and the program output (printf).
    - *After Submit:* a large verdict line (Accepted green, others red), "k / n testcases passed", and:
      - for Wrong Answer, the failing case (inputs truncated, diff grid);
      - for Compile Error, the log, with editor line marking (reuse);
      - for Runtime Error or Memory Error, the message and sanitizer report with `your_code.cu:NN` jump links (reuse);
      - for Accepted, a **runtime card**: your ms, GB/s or GFLOP/s, the tier badge, "1.08× reference · 4.2× faster than naive", and a small **SVG runtime chart** (a log-scale axis with markers for naive, reference, alt approaches, and your earlier accepted submissions as dots, with this submission highlighted). Don't show fake percentiles: everything is measured.
- **Puzzles integration:** the puzzle page gets a "Practice this" section at the end of the lesson (from `/api/puzzles` `practice`) linking to problems.

## 5. Content specs

### 5.1 `description.md`
```markdown
Write a program that ... (2–6 short paragraphs: what to compute, with math when it helps,
the memory layout, e.g. "row-major, element (i, j) at A[i * N + j]").

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and launch configuration.
- External libraries (cuBLAS, CUB, Thrust, …) are not allowed.
- (problem-specific: in-place, output order, tie-breaking, accumulation precision, etc.)

## Constraints
- 1 ≤ N ≤ 100,000,000
- -1000.0 ≤ A[i], B[i] ≤ 1000.0
- Performance is measured with N = 25,000,000
```
- Don't put examples in description.md: the UI renders them from meta.
- The constraints MUST match the tests (verify checks that the largest test size is ≤ the stated max, using a simple parse of "≤ <number>" lines where possible; otherwise it's a manual check).
- Write precisely and without ambiguity, defining tie-breaking, the expected precision, and the behaviour at edges.

### 5.2 `editorial.md` (LeetCode-editorial quality, the main teaching value)
```markdown
## Overview
The key insight in a few sentences. Which puzzle concepts it builds on (link: [Puzzle 18](#/puzzles/p18_reduce_sum)).

## Approach 1: <name>   (naive)
### Intuition
### Implementation
```include cuda/naive.cu```
### Complexity
Work, span/depth where relevant, global memory traffic (bytes moved), arithmetic intensity, and why it's slow.

## Approach 2: <name>   (solution)
… same structure; explain each optimization and why it helps on this hardware …

## Performance on your GPU
```perf-table```
One or two sentences interpreting the numbers you measured (vs DRAM peak ~672 GB/s or the FP32 peak).

## Common mistakes
- 3–5 concrete bugs (missing guard, race, overflow, precision, ...) and the verdict each produces.

## Going further
Pointers to related problems and real-world implementations (CUB, FlashAttention, CUTLASS concepts), in words, with no copied code.
```
- Easy problems may have a single approach (with naive.cu optional), but still need Overview/Complexity/Common mistakes.
- Editorial numbers must come from your actual measurements on this GPU.

### 5.3 Difficulty calibration
- **Easy:** one kernel, a direct thread-to-data mapping (1D/2D), no inter-thread cooperation. A correct naive solution gets gold or silver.
- **Medium:** needs cooperation (shared memory, reductions, scans, atomics, tiling) or multiple kernels. Naive-vs-optimized differs ≥1.5×.
- **Hard:** combines several techniques (online softmax plus tiling, multi-pass sorts, graph frontiers, tensor cores), with non-trivial correctness and a large optimization headroom.

## 6. Quality bar per problem (verify enforces most of this)

- ≥ 2 example tests with `expect`; ≥ 3 edge/small tests; ≥ 1 heavy bench test (working set > 48 MB for memory-bound problems; compute-bound problems sized so the reference takes ≥ 0.2 ms).
- `solution.cu` is Accepted with tier gold (it is the reference). `naive.cu` (when present) is Accepted and **strictly lower perf tier** than solution, *or* the editorial honestly explains why the naive version is already near-optimal on this GPU and `meta.perf` is false. Every `alt_*.cu` is Accepted.
- `starter.cu` compiles and is **not** Accepted.
- At least one deliberate-bug variant per Medium/Hard problem (in the scratchpad, not the repo) must produce the expected non-Accepted verdict. Record it in the phase's progress note.
- Verify takes < 90 s for the problem.

## 7. Problem bank (100 problems)

Signatures follow §2's conventions. Choose exact parameter names and constraints yourself, consistently. "L:" lists the `learn` puzzles. ★ = inspired by a LeetGPU topic.

### Easy (1–30)
| # | slug | spec | L: |
|---|---|---|---|
| 1 | vector-add ★ | C = A + B | p02, p06 |
| 2 | saxpy | out = a·x + y (float scalar `a`) | p02, p06 |
| 3 | relu ★ | out = max(x, 0) | p06 |
| 4 | leaky-relu ★ | slope `alpha` for x<0 | p06 |
| 5 | sigmoid ★ | stable for large \|x\| | p06 |
| 6 | gelu ★ | tanh approximation (state the formula) | p06 |
| 7 | silu ★ | x·σ(x) | p06 |
| 8 | value-clipping ★ | clamp to [lo, hi] | p06 |
| 9 | reverse-array ★ | in-place reversal (inout) | p03, p06 |
| 10 | matrix-addition ★ | M×N | p07 |
| 11 | matrix-copy ★ | M×N, with a non-square, odd-sized test | p07 |
| 12 | matrix-transpose ★ | rows×cols → cols×rows (correctness; perf not graded at Easy) | p07, p20 |
| 13 | rgb-to-grayscale ★ | interleaved RGB float → gray (weights given) | p07 |
| 14 | color-inversion ★ | RGBA uint8 in-place, alpha untouched | p06 |
| 15 | interleave ★ | out[2i]=a[i], out[2i+1]=b[i] | p06 |
| 16 | image-flip | H×W×C uint8 horizontal flip | p07 |
| 17 | swiglu ★ | input 2N → silu(x1)·x2 | p06 |
| 18 | geglu ★ | input 2N → gelu(x1)·x2 | p06 |
| 19 | rainbow-table ★ | R rounds of a stated 32-bit hash (e.g. FNV-1a over the 4 bytes) per element, exact | p06 |
| 20 | one-hot | int labels (N) → N×C float | p07 |
| 21 | gather | out[i] = src[idx[i]] | p06 |
| 22 | outer-product | u(M), v(N) → M×N | p05, p07 |
| 23 | polynomial-eval | coeffs (D ≤ 32) + x array → p(x) via Horner (tolerance relative) | p06 |
| 24 | mandelbrot | W×H pixels, region, max_iter → iteration counts. **Custom check:** ≤ 0.1% of pixels may differ (FMA contraction near the set boundary), and say so in the description | p07 |
| 25 | threshold | uint8 image, T → 0/255 | p06 |
| 26 | count-equal ★ | count the elements == K (int) → int | p18 |
| 27 | matrix-vector | y = A·x, M×N row-major (naive) | p14, p15 |
| 28 | conv1d-valid ★ | valid 1D convolution, kernel ≤ 2047 | p11 |
| 29 | linear-relu ★ | Y = relu(X·Wᵀ + b), small batch (naive ok) | p15 |
| 30 | pairwise-distance-aos | N points as interleaved float3 → ‖p_i − q_i‖ | p06 |

### Medium (31–75)
| # | slug | spec | L: |
|---|---|---|---|
| 31 | reduction-sum ★ | sum of N floats (N up to 50M) → 1 float; tolerance relative to Σ\|x\| | p18 |
| 32 | dot-product ★ | | p10, p18 |
| 33 | argmax | first index of the max (ties → smallest index) | p17, p18 |
| 34 | row-argmax ★ | M×N → M ints | p14 |
| 35 | softmax ★ | 1D, N up to 10M (multi-block reduction), stable | p22 |
| 36 | log-softmax-rows | M×N | p22 |
| 37 | layer-norm ★ | rows, gamma, beta, eps | p14, p22 |
| 38 | rms-norm ★ | | p14 |
| 39 | batch-norm ★ | training mode: per-column mean/var over N rows, then normalize | p14 |
| 40 | histogram ★ | ints in [0, B), B ≤ 1024; skewed + uniform benches | p21 |
| 41 | prefix-sum ★ | inclusive, N up to 50M, float (tolerance) | p12, p13 |
| 42 | segmented-prefix-sum ★ | with head flags | p13 |
| 43 | stream-compaction ★ | keep x > 0 **in original order** → out + count | p13, p19 |
| 44 | mean-squared-error ★ | → 1 float | p18 |
| 45 | cross-entropy ★ | logits N×C + int labels → mean loss | p22 |
| 46 | kl-divergence ★ | row distributions P, Q → per-row KL | p14 |
| 47 | top-k ★ | k ≤ 64 largest values, sorted descending (custom: exact multiset) | p17 |
| 48 | gemm ★ | C = α·A·B + β·C (inout C, restore for bench) | p16 |
| 49 | batched-matmul ★ | B × (M×K · K×N) | p16 |
| 50 | matmul-fp16 ★ | half inputs, float accumulation, half output | p16, p23 |
| 51 | spmv-csr ★ | CSR (custom gen, skewed row lengths) · x | p14, p17 |
| 52 | conv2d ★ | single channel, valid, kernel ≤ 31×31 | p11 |
| 53 | gaussian-blur ★ | given kernel weights, clamp-to-edge borders | p09, p11 |
| 54 | max-pool-2d ★ | N, C, H, W, kernel, stride, padding | p07 |
| 55 | jacobi-2d ★ | T iterations of a 5-point stencil, fixed boundary | p09 |
| 56 | integral-image ★ | 2D inclusive scan | p13 |
| 57 | rope ★ | rotary embedding on (seq, heads, dim) | p07 |
| 58 | embedding-lookup ★ | token ids → rows of a table | p07 |
| 59 | scatter-add ★ | out[idx[i]] += val[i] (float, tolerance) | p18 |
| 60 | range-sum-queries ★ | Q queries [l, r] over an array → sums | p13 |
| 61 | n-body-forces ★ | O(N²) with softening, shared-memory tiling | p16 |
| 62 | nearest-neighbor ★ | index of the nearest data point per query (generate integer coords to avoid near-ties; ties → lower index) | p10 |
| 63 | merge-sorted ★ | merge two sorted float arrays (merge path) | p13 |
| 64 | adamw-step ★ | fused update of params/m/v (inout; restore for bench) | p06 |
| 65 | quantize-int8 | per-row absmax scale → int8 + scales (round half to even; custom check allows ±1) | p14 |
| 66 | dequantize-int4 ★ | packed int4 + group scales → float | p06 |
| 67 | nchw-to-nhwc | layout permutation, perf graded | p20 |
| 68 | hadamard-transform ★ | FWHT on rows of length 2^k | p12 |
| 69 | linear-recurrence ★ | h_t = a_t·h_{t−1} + b_t (affine scan) | p13 |
| 70 | causal-depthwise-conv1d ★ | (batch, channels, length), kernel K | p11 |
| 71 | group-norm ★ | | p14 |
| 72 | fused-residual-rmsnorm ★ | out = rmsnorm(x + residual), also writes the sum | p14 |
| 73 | moe-topk-gating ★ | softmax over E experts per token → top-k indices and renormalized weights (ties → lower index) | p17 |
| 74 | sliding-window-max | window W over N → N−W+1 maxima | p09 |
| 75 | prime-sieve | flags for 0..N and a count of primes ≤ N | p18 |

### Hard (76–100)
| # | slug | spec | L: |
|---|---|---|---|
| 76 | softmax-attention ★ | single head: softmax(QKᵀ/√d)·V, M queries, N keys | p16, p22 |
| 77 | causal-attention ★ | | p16, p22 |
| 78 | multi-head-attention ★ | (batch, heads, seq, d) | p16, p22 |
| 79 | flash-attention | seq up to 16k, d = 64. The description challenges you to avoid materializing N×N (the editorial teaches online softmax). Perf is graded vs a tiled online-softmax reference. | p16, p22 |
| 80 | grouped-query-attention ★ | | p16, p22 |
| 81 | sliding-window-attention ★ | | p22 |
| 82 | linear-attention ★ | | p16 |
| 83 | paged-attention-decode ★ | block tables (custom gen) | p22 |
| 84 | radix-sort ★ | uint32, N up to 50M, exact | p13, p21 |
| 85 | sort-floats ★ | any algorithm, negatives, no NaN | p13 |
| 86 | kmeans ★ | fixed iterations from given centroids; outputs labels + centroids (custom tolerance on near-ties) | p18 |
| 87 | fft-1d ★ | complex interleaved, N = 2^k up to 2^22, tolerance relative to the norm | p12 |
| 88 | bfs ★ | CSR graph, source → int distances (−1 if unreachable) | p19 |
| 89 | floyd-warshall ★ | V ≤ 2048, int weights, INF convention defined | p16 |
| 90 | connected-components ★ | → labels (custom check: partition equivalence) | p19 |
| 91 | int8-gemm ★ | int8 inputs, int32 output, exact (dp4a allowed) | p16 |
| 92 | tensor-core-gemm | fp16 in, fp32 out; perf vs a WMMA/mma reference | p23 |
| 93 | fused-linear-cross-entropy ★ | loss without materializing full logits (gpu oracle for heavy tests) | p16, p22 |
| 94 | layernorm-backward ★ | dx, dgamma, dbeta | p14 |
| 95 | attention-backward ★ | single head, small dims, dQ dK dV | p16, p22 |
| 96 | top-p-sampling ★ | given probs and a uniform u per row → index (sort desc, ties → lower index, state it precisely) | p17 |
| 97 | non-max-suppression ★ | boxes, scores, IoU threshold → kept indices sorted by score (exact) | p19 |
| 98 | selective-scan ★ | Mamba-style SSM scan | p13 |
| 99 | moe-dispatch ★ | permute tokens by expert, stable order, plus offsets | p13, p19 |
| 100 | transformer-block ★ | capstone: LN → causal MHA → residual → LN → GELU MLP → residual (small dims, gpu oracle for heavy) | p16, p22 |

If a problem turns out infeasible as specified (e.g. a CPU reference far too slow even with the GPU oracle, or an unavoidable flaky check), you may adjust its spec. Document why in the progress note. Keep the numbering stable.

## 8. `pz.py arena verify`: what it enforces

For each problem:
1. meta.json validates: schema, tags exist in tags.json, `learn` puzzles exist, `similar` slugs exist (a warning until Phase G, then an error), ≥2 examples with `expect`, ≥1 heavy bench if `perf`.
2. The example `expect` values match the CPU reference (this is a self-test of reference.h).
3. `cuda/solution.cu`: Accepted, gold. The GPU oracle (if used) agrees with the CPU on every non-heavy test.
4. `cuda/starter.cu`: compiles, not Accepted.
5. `cuda/naive.cu` (required when `perf`): Accepted, with a strictly lower perf tier than solution.
6. `cuda/alt_*.cu`: Accepted.
7. description.md and editorial.md exist and contain the required headings. The editorial's `include` fences reference existing files.
8. The measured approach timings are written to `build/arena_perf.json` (so the Solutions tab shows them).
9. Print one line per problem: `OK  031 reduction-sum  Medium  sol=0.105ms gold  naive=24.1ms(very slow)  12.3s`, plus details for failures with `-v`. Exit non-zero on any failure.

Also: `lists.json` slugs exist, ids are unique and contiguous, and directory names match `NNN-slug`.

## 9. Phases (each phase is one subagent; stop after your phase and report)

**Order: A → B → H → I → C → D → E → F → G.** H and I (the §11 problem kinds) come right after the frontend, so all infrastructure lands before the bulk content phases.

| Phase | Scope | Exit criteria |
|---|---|---|
| **A: Engine + pilots** | §3 entirely (incl. harness extensions, CLI, API), tags.json, an empty-ish lists.json. **6 pilot problems** that exercise every feature: **1 vector-add** (basic), **12 matrix-transpose** (2D shape display), **31 reduction-sum** (scratch buffers, tolerance, perf + naive), **47 top-k** (custom checker), **51 spmv-csr** (custom generator), **76 softmax-attention** (gpu oracle, Hard). | `pz.py arena verify` OK for all 6. Puzzles `pz.py verify` still all OK. Deliberate-bug verdicts demonstrated: WA, CE (incl. forbidden include), RE, TLE, Memory Error, Race Detected. API smoke-tested with urllib. |
| **B: Frontend** | §4 entirely: landing, nav, routes and redirects, problem list, problem page (all tabs, console, custom cases, runtime chart), puzzles "Practice this", config.js, **plus the §11.6 UI items** (kind badge/filter, resources card, design-problem description layout). | Headless-Chrome screenshots: landing, problem list, a problem page for Description / Editorial / Solutions / Submissions, Run result, Accepted submit, WA submit, CE submit, puzzle page with "Practice this", old `#/p/p03_guards` redirect. No JS errors. Width 400px usable. |
| **H: Program kind** | §11 infrastructure (design.cuh resource tracking, limits, new verdicts, host-memory modes) + problems 101–108 | verify OK for 101–108; every new verdict demonstrated; kernel problems and puzzles still verify |
| **I: Design kind** | problems 109–120 | verify OK |
| **C: Easy bank** | Problems 2–11, 13–30 (the remaining Easy). | verify OK for all Easy problems |
| **D: Medium I** | 32–53 (excluding pilots) | verify OK |
| **E: Medium II** | 54–75 | verify OK |
| **F: Hard I** | 77–88 | verify OK |
| **G: Hard II + polish** | 89–100, lists.json complete, `similar` links resolved, README section, full `pz.py arena verify` twice, full puzzles verify | Everything OK twice. Progress notes complete. |

Log each phase in `docs/ARENA_PROGRESS.md`: files, verify output, measured numbers, deliberate-bug results, deviations, and anything unverified.

## 10. Gotchas

- Including `solution.cu` inside `namespace ref { }`: standard headers are already included at the top of the driver, so their include guards make re-inclusion a no-op. Solutions may only include headers the driver pre-includes (verify catches violations by compiling every solution in the namespace).
- `solve` is C++-linkage in both user and ref code (`::solve` vs `ref::solve`), so there's no clash. If a user writes `extern "C"`, it still links. Test that case once.
- `__half` scalars and arrays: generate as float, then convert. The CPU reference receives a `__half*` (convert with `__half2float` on the host; that works with cuda_fp16.h).
- CPU vs GPU float differences: GPU FMA contraction and different summation orders mean tolerances must be principled. For integer-valued outputs derived from floats (argmax, nearest neighbour, mandelbrot, kmeans labels), design inputs that avoid near-ties (integer-valued data) or use a custom checker, and say so in the description.
- Heavy tests with a CPU oracle must stay under ~3 s of CPU time; otherwise use `"oracle": "gpu"`.
- Benchmarks must not include host↔device copies; the driver uploads before timing.
- Keep the generated driver readable (it's helpful when debugging): one function per test.

## 11. Problem kinds: Kernel, Program, Design (LLD-style)

The owner wants LeetCUDA to go beyond "write `solve` on device pointers". Every problem has a `kind`, shown as a badge and usable as a filter:

| kind | badge | what you write | what it teaches |
|---|---|---|---|
| `kernel` (default, §2) | **Kernel** | `solve()` on **device** pointers | kernel-level parallelism and optimization |
| `program` | **Program** | `solve()` on **host** pointers: you own `cudaMalloc`, H2D/D2H copies, streams, pinned buffers, `cudaFree`, error handling. The timing is end to end. | data movement, transfer/compute overlap, memory budgets, out-of-core processing, launch overhead |
| `design` | **Design** | a **stateful C-style API** (`create`/operations/`destroy`) that the judge drives with a sequence of operations, LeetCode-"Design HashMap"-style | system design on the GPU: data residency, buffer lifetimes and growth, batching, amortizing transfers, GPU data structures, resource budgets |

### 11.1 How program/design problems are tested
- There is no generated driver. Each problem has a hand-written `cuda/test.cu` (like the puzzles' test.cu) that includes `harness.cuh`, then `arena/common/design.cuh`, then `user_kernel.cu`, registers tests (examples flagged for `--examples`), and calls `pz::run_all`. The judge's Run/Submit/sanitizer/perf pipeline is identical (Phase A leaves this hook).
- The CPU reference lives in `reference.h` (for design problems, a reference *class* implementing the same API on the host, e.g. `std::unordered_map` for a GPU hash map). Op sequences come from deterministic generators in test.cu, with a few hand-written example sequences.
- **Host memory mode** (program kind): meta `"host_memory": "pageable" | "pinned"` says how the harness allocates the host inputs and outputs it passes to `solve`. The description must say which, because overlap with `cudaMemcpyAsync` needs pinned memory.
- **Benchmarks** time the whole thing: `solve` including its transfers, or for design problems the whole op sequence including `create` and `destroy`.

### 11.2 Resource tracking (`arena/common/design.cuh`)
After `cuda_runtime.h` is included and **before** the user code, define tracking wrappers and macros so user calls are counted:
- `cudaMalloc`, `cudaMallocAsync`, `cudaMallocManaged`, `cudaMallocHost`, `cudaHostAlloc`, `cudaFree`, `cudaFreeAsync`, `cudaFreeHost`, `cudaMemcpy`, `cudaMemcpyAsync`, `cudaMemcpy2D(Async)`, `cudaMemset(Async)`.
- `cudaMalloc` is a template overload in the CUDA headers, so the wrapper must be a template accepting `T**`. Test this carefully, including user code that `#include <cuda_runtime.h>` again.
- Tracked: device bytes live/peak, number of allocations, pinned host bytes, H2D/D2H/D2D bytes, number of memcpy calls. The harness emits `{"type":"resources", ...}` per test (Phase A passes these through).
- A backup leak check: `cudaMemGetInfo` before and after each test, with a small tolerance for context allocations.
- This is an honor system: a determined user could bypass the macros. Say so in the README; it's for learning, not a contest.

### 11.3 Limits and new verdicts
meta `"limits"` are expressions over scalars or op-sequence sizes, e.g.:
```jsonc
"limits": {"device_bytes_peak": "256*MB", "h2d_bytes": "1.05*total_input_bytes", "allocations": "8", "leaked_bytes": "0"}
```
Expose the needed names from test.cu through the resources event (`pz::resource_limit("h2d_bytes", value)`), or evaluate them in the judge. Verdict precedence becomes: Compile Error > Runtime Error > Wrong Answer > Time Limit Exceeded > **Resource Limit Exceeded** (name the limit, your value vs the allowed value) > **Memory Leak** (live device bytes after destroy/return) > Memory Error > Race Detected > Accepted. Accepted results also show a resources summary next to the runtime card.

### 11.4 Content specs for program/design problems
**description.md** reads like an LLD prompt:
```markdown
(Scenario: 1–2 paragraphs of realistic context: "You are building the GPU side of a vector-search service…")

## API
(code block with the exact functions/struct you implement and the semantics of every call, incl. ownership: who allocates what, which pointers are host or device, thread safety: single-threaded caller)

## Requirements
### Functional
### Non-functional
(budgets / limits from meta, host memory mode, performance measured on op sequence X)

## Example
(an op sequence with its outputs; this MUST match an `example` test in test.cu exactly)

## Constraints
```
**editorial.md** for these kinds:
```markdown
## Overview
## Clarifying the requirements      (access patterns, what dominates cost, which limits bind)
## Design 1: <straightforward>      (e.g. upload everything on every call) — code include, why it's correct, why it fails the limits/perf
## Design 2: <good>                 (data structures, memory layout, buffer lifetime and growth policy, stream/event usage)
## Resource & performance analysis  (bytes moved, transfers vs compute time; PCIe ≈ 25 GB/s vs HBM/GDDR ≈ 672 GB/s on this machine. MEASURE the PCIe number and report it)
## Trade-offs and alternatives
## Common mistakes                  (incl. which verdict each produces)
```
Measure this machine's real H2D/D2H bandwidth (pageable vs pinned) once in Phase H, and record it in ARENA_PROGRESS.md for editorials to cite.

### 11.5 Problems 101–120
All are CUDA-only for now (`program` and `design` problems may never get Triton versions; that's fine, since the language registry just won't list Triton for them).

**Program (101–108)**
| # | slug | difficulty | spec |
|---|---|---|---|
| 101 | e2e-vector-add | Easy | Your first full program: allocate, copy, launch, copy back, free, and check errors (`cudaGetLastError`). Limits: leaked_bytes 0. |
| 102 | image-pipeline | Medium | grayscale → 5×5 blur → Sobel magnitude → threshold on a large RGB image (pageable). Keep intermediates on the device (limit: h2d ≈ input bytes, d2h ≈ output bytes). |
| 103 | overlapped-transform | Medium | Apply an elementwise transform to a ≥1 GB pinned buffer. The reference chunks across streams to overlap H2D/compute/D2H. Perf graded vs reference, with a single-stream naive version. |
| 104 | out-of-core-stats | Medium | Sum, min, max and a 256-bin histogram of a 2 GB float array under a `device_bytes_peak` of 128 MB (forces chunked streaming). |
| 105 | out-of-core-sort | Hard | Sort ~1 GB of uint32 with a device budget of 256 MB (chunk sort on the GPU + k-way merge; the design trade-offs are in the editorial). |
| 106 | many-small-gemms | Medium | 10,000 tiny matrix products with mixed sizes ≤ 32, given in host arrays. Teaches launch overhead and batching (one launch vs 10k). |
| 107 | matrix-chain | Hard | Evaluate A1·A2·…·Ak (dims given): choose the multiplication order (DP on the host), reuse device buffers under a memory limit, GEMM kernels. |
| 108 | text-search | Medium | Count (overlapping) occurrences of a pattern (≤ 64 bytes) in ≥ 512 MB of text, processed in chunks with correct boundary handling (halo overlap between chunks). |

**Design (109–120)**
| # | slug | difficulty | API sketch |
|---|---|---|---|
| 109 | buffer-pool | Medium | `pool_create(bytes)`, `pool_alloc(pool, size) → device ptr` (256-B aligned), `pool_free(pool, ptr)`, `pool_destroy`. The driver interleaves allocations with kernels that write patterns, checks no live allocations overlap, and limits `allocations` (cudaMalloc calls) to a small number. |
| 110 | streaming-stats | Medium | `stats_push(batch)` and `stats_query() → count, mean, variance, min, max` over all data and over the last W batches. Parallel Welford/Chan merging; data stays on the device. |
| 111 | gpu-hash-map | Hard | `map_create(capacity)`, `map_insert(keys, values, n)`, `map_lookup(keys, n, out_values, out_found)`, `map_erase(keys, n)` with batched host arrays. Open addressing with atomicCAS, tombstones, a load-factor/resize policy. Reference: `std::unordered_map`. |
| 112 | vector-index | Hard | `index_create(dim)`, `index_add(vecs, ids, n)`, `index_remove(ids, n)`, `index_search(queries, q, k, out_ids, out_scores)` (inner product, ties → lower id). Limit: H2D ≤ ~1.1× the bytes of everything added plus queries (no re-upload). Batched brute-force top-k. |
| 113 | particle-engine | Medium | `sim_create(n, params)`, `sim_set_state(host pos/vel)`, `sim_step(dt, steps)`, `sim_get_positions(host out)`. State stays resident. Limit: D2H only when positions are requested. |
| 114 | mlp-inference-server | Medium | `server_load(weights)` once, `server_infer(batch_host, n, out_host)` with varying batch sizes. Limits: weights uploaded once; the number of allocations is bounded (geometric buffer growth). |
| 115 | kv-cache-manager | Hard | Paged KV cache: `kv_create(pages, page_size, heads, dim)`, `kv_append(seq, k, v, tokens)`, `kv_free_seq(seq)`, `kv_attend(seq, q, out)`. Page allocator + paged attention; reuse freed pages; a fixed device budget. |
| 116 | graph-service | Hard | `graph_load(csr)` once; batched queries `bfs_dist(src[], dst[])` and `khop_count(src[], k)`. The graph stays resident; per-query scratch is reused. |
| 117 | priority-queue | Medium | `pq_push(scores, ids, n)`, `pq_pop_top(k, out)` (removes the top k; ties → lower id). A GPU-friendly design (bucketed or batched heap, or sort-on-demand with a dirty flag); the trade-offs are in the editorial. |
| 118 | sparse-matrix-builder | Hard | `smb_add(rows, cols, vals, n)` (COO batches, duplicates summed), `smb_finalize()` → CSR on device (sort by key + segmented reduce + scan), `smb_spmv(x, y)`. |
| 119 | prefetching-dataloader | Medium | `dl_create(dataset_host_pinned, batch)`, `dl_next(device ptr out)` returns the next batch already on the device while the following one is being copied (streams/events, double buffering). Perf: a consumer kernel runs between calls, so overlap matters. |
| 120 | timeseries-rollups | Hard | `ts_ingest(sensor_ids, timestamps, values, n)` (out of order within a batch), `ts_query(sensor_lo, sensor_hi, t0, t1) → count/sum/min/max` in batched queries. Design the device layout (time-bucketed segments). |

### 11.6 UI additions (Phase B builds these, so they're ready when H/I land)
- A kind badge on list rows and on the problem header (Kernel / Program / Design), plus a **kind filter** on the problem list. A study list **"System Design on GPU"** (109–120, plus 102, 103, 104) gets added in Phase I.
- Results: render the `resources` event as a compact card (peak device memory, allocations, H2D/D2H bytes, leaks) with any limit shown as "value / limit" and over-limit values in red. Show the Resource Limit Exceeded and Memory Leak verdicts.
- For program/design problems the Testcase console tab shows the example op sequences read-only (custom input is kernel-only for now).
- `config.js` gets the kind display names and short descriptions (shown as a tooltip and on the list's filter help).
