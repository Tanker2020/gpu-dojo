# CUDA Puzzles: Implementation Plan

**Audience:** the engineer (Sonnet 5.5) implementing the rest of this project.
**Goal:** a self-hosted, CUDA C++ take on "learn GPU programming through puzzles". It has three parts:

1. **Lessons**: one written lesson per puzzle that teaches a GPU concept from first principles.
2. **Puzzle checker**: compiles your kernel with `nvcc`, runs it against tests on the real GPU, runs `compute-sanitizer`, benchmarks it against a reference solution, and scores it out of 100.
3. **Web app**: browse puzzles, read lessons, edit code, press Run, and see the results with visual diffs.

Read this whole document before writing any code. Where it says **MUST**, do exactly that. Where it gives you latitude, use good judgment and keep the work consistent with the code that already exists.

---

## 0. Ground rules

- **Original content only.** The inspiration is the Mojo GPU puzzles (puzzles.modular.com) and Sasha Rush's GPU-Puzzles. Do **not** copy prose, diagrams, or code from either one. Every lesson, hint, and solution here is written fresh for CUDA C++.
- **Stdlib only on the backend.** Python 3.12 standard library plus the CUDA toolkit. No pip installs. No Node and no build step for the frontend: plain HTML/CSS/JS. Optional CDN libraries are allowed **only** with a working fallback (see §6).
- **Don't change the harness/runner contracts** (§3, §4) unless a puzzle genuinely needs it. If you extend them, keep backwards compatibility, then re-run `python3 pz.py verify` on all puzzles.
- **Verify every puzzle as you write it** (`python3 pz.py verify <n>`). Do not batch-write 20 puzzles and test them at the end.
- **Never weaken a test to make a reference solution pass.** If the solution fails, fix the solution or find the real bug.
- Report honestly at the end: list anything skipped, flaky, or not verified.

## 1. Environment (already set up)

| Item | Value |
|---|---|
| OS | Ubuntu 24.04 container, root |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER, compute capability 8.9 (Ada), 16 GB |
| CUDA | 13.4 at `/usr/local/cuda` (`nvcc`, `compute-sanitizer` on PATH) |
| Python | 3.12 (installed via apt). **No** curl, Node, or pip packages. Use `python3 -c "import urllib.request..."` for HTTP smoke tests. |
| Compile flags | `-std=c++17 -O2 -arch=native -lineinfo` (see `runner.compile_submission`) |

## 2. What already exists (done; review it, don't rewrite it)

```
/root/Cuda_Code/projects/gpu-dojo/
  pz.py                     CLI: serve | list | check <puzzle> | verify [puzzles]
  server.py                 stdlib HTTP server + JSON API (serves web/)
  checker/harness.cuh       C++ test harness (namespace pz) included by every test.cu
  checker/runner.py         compile → run → sanitize → perf → score pipeline
  puzzles/p01_map/          the first puzzle: the template for all the others
      meta.json  starter.cu  solution.cu  test.cu      (lesson.md is still TODO)
```

Verified so far: `python3 pz.py verify 1` → `OK p01_map solution=100 solved=True starter=0`. `GET /api/puzzles` and `POST /api/puzzle/p01_map/run` work.

Runtime-generated (git-ignore these): `build/` (binaries, the reference perf cache `build/ref_perf.json`) and `workspace/` (your code, `<id>.cu`, plus `progress.json`).

## 3. Harness contract (`checker/harness.cuh`)

Read the file. The summary below is what a puzzle author uses.

**How a `test.cu` is laid out (mandatory order):**
```cpp
#include "harness.cuh"
// (optional extra headers, e.g. #include <mma.h>)
#define TPB 8            // puzzle constants the user's kernel may use, BEFORE the include
#include "user_kernel.cu"  // the runner writes the user's code here (found via -I build dir)

static void run_case(...) { ... }

int main(int argc, char** argv) {
    pz::add_test("name shown to user", points, [] { run_case(...); } /*, heavy=false */);
    ...
    return pz::run_all(argc, argv);
}
```

**API:**

| Function | Purpose |
|---|---|
| `pz::DBuf<T> d(n)` | Device buffer, **uninitialized** (filled with the 0xA5 byte pattern, like garbage). Use it for outputs the kernel must fully write. |
| `pz::DBuf<T> d(n, value)` | Device buffer filled with `value`. Use it for accumulators (`atomicAdd` targets, counters, histograms), e.g. `DBuf<float> out(1, 0.f)`. |
| `pz::DBuf<T> d(hostvec)` | Device copy of a host vector. |
| `d.ptr()`, `d.host()`, `d.upload(v)` | Raw device pointer, copy back to the host, re-upload. |
| `pz::sync("what")` | `cudaGetLastError` + `cudaDeviceSynchronize`. Throws on error, with a beginner-friendly hint. **Call it after every launch.** |
| `pz::expect_close(label, got, exp, rows=1, cols=-1, atol=1e-5, rtol=1e-5)` | Elementwise compare. `rows`/`cols` only affect how the diff is displayed (use the real 2D shape for matrices). |
| `pz::expect_equal(label, got, exp, rows, cols)` | Exact compare (ints, or floats that are exact). |
| `pz::expect_true(label, cond, msg)` | Arbitrary check. |
| `pz::check_guards(dbuf, "out")` | Detects out-of-bounds writes via canary zones. Call it for **every output buffer** in Chapters 1–2. It's cheap; call it everywhere. |
| `pz::show(label, vec, rows, cols)` | Attach an input array for display (the first 64 elements / a 16×16 window). |
| `pz::launch_info(grid, block, smem)` / `pz::info(k, v)` | Notes shown alongside the test. Always call `launch_info`. |
| `pz::bench(name, bytes, flops, lambda)` | Benchmark a launch (median of 30). Only runs if the test passed so far and perf is enabled. `name` must be stable: it's the key used to compare against the reference. |
| `pz::arange`, `pz::rand_floats(n, lo, hi, seed)`, `pz::rand_ints(n, lo, hi, seed)`, `pz::ceil_div` | Data helpers. Always use fixed seeds. |
| `heavy = true` (4th arg of `add_test`) | Test is skipped under compute-sanitizer. **MUST** be set for big sizes and for any test that calls `bench`. Sanitizers run 10–100× slower. |

**Modes:** the binary runs normally (guards on, perf on) and then under `compute-sanitizer ... --sanitize` (guards off so memcheck sees exact bounds, perf off, heavy tests skipped). Every puzzle therefore **MUST** have at least one non-heavy test that exercises the kernel fully, including partial blocks and edge cases.

**Exactness tip:** for reductions/scans whose summation order differs between GPU and CPU, either use `rand_ints` with small ranges (sums stay exactly representable below 2^24) or use a tolerance computed in `double`, e.g. `atol = 1e-5 * Σ|x|`.

## 4. Runner & scoring contract (`checker/runner.py`)

Pipeline: rules → compile → run → sanitizers (always run, even when tests fail; points only when every test passes) → perf (only when every test passes and `scoring.perf > 0`) → score.

- Score = `tests * (earned_points / total_points)` + `sanitizer` (all-or-nothing) + `perf * tier_fraction`. Halved if a rule is violated.
- Perf tiers compare your median time with the **reference solution's** time on the same GPU (cached in `build/ref_perf.json`, keyed by GPU + source hash): ratio ≤1.15 gold (100%), ≤1.6 silver (75%), ≤2.5 bronze (50%), ≤5 slow (25%), else 0.
- `solved` = every test passes + sanitizers clean + no rule violations.
- The result JSON shape (consumed by the frontend; see `runner.check`): `status` (`ok|compile_error|runtime_error|timeout`), `compile{ok,log,diagnostics[{line,severity,message}]}`, `device`, `rules[{desc,ok}]`, `tests[{name,points,passed,not_run?,skipped?,checks[...],shows[...],info[[k,v]...]}]`, `fatal`, `stdout`, `sanitizer[{tool,clean,summary,report}]`, `perf[{name,ms,gbps?,gflops?,ref_ms?,ratio?,tier?}]`, `score{...}`, `solved`, `elapsed`, `progress`.
- A check object (from `expect_close`) has: `label, passed, message, shape[r,c], origin[r0,c0], expected[[..]], actual[[..]], bad[{idx,flat,exp,got}], n_bad, n`. Non-finite values are emitted as the strings `"nan"`, `"inf"`, `"-inf"`.

**Runner tasks for you (small):**
1. `pz.py verify`: for puzzles that have a `naive.cu` (perf puzzles), also run it and **assert that its perf score is strictly below the reference's** (prove the perf tiers actually discriminate). Print the naive result in the verify line.
2. Add a `.gitignore` with `build/`, `workspace/`, `__pycache__/`.

## 5. Puzzle authoring spec

Each puzzle is a directory `puzzles/pNN_slug/` containing:

| File | Content |
|---|---|
| `meta.json` | `title`, `number`, `chapter`, `summary` (one line), `concepts` (list of short tags), `hints` (2–4 progressively more revealing strings; the last one is close to the answer but is not the code), optional `rules`, `sanitizers`, `scoring`, `nvcc_flags`. |
| `lesson.md` | The lesson (spec below). |
| `starter.cu` | A header comment (puzzle name, task in 2–4 lines, which constants the harness defines and their values, the launch configuration) + the kernel signature(s) with the body `// FILL ME IN (roughly N lines)`. **MUST compile** and **MUST NOT solve**. No other code. |
| `solution.cu` | The reference solution, with comments explaining *why* (not just what). For perf puzzles it must be a genuinely good implementation of the technique the lesson teaches, because it sets "gold". |
| `naive.cu` | Perf puzzles only: a correct but naive kernel with the same signature (used by `verify`). |
| `test.cu` | Tests (see §3). Test names describe the configuration, e.g. `"size = 20, TPB = 8 (3 blocks, last one partial)"`. Points per puzzle sum to 100 (they're normalized anyway, but keep it readable). |

`meta.json` extras:
```json
"rules": [
  {"desc": "uses shared memory (__shared__)", "pattern": "__shared__", "require": true},
  {"desc": "does not use atomics", "pattern": "atomic\\w*\\s*\\(", "require": false}
],
"sanitizers": ["racecheck", "synccheck"],    // memcheck always runs; add these for any shared-memory puzzle
"scoring": {"tests": 50, "sanitizer": 20, "perf": 30}   // perf puzzles; default is 70/30/0
```
Rule patterns are regexes run on the source with comments and string literals stripped.

**Constants:** the harness `#define`s them before including the user code. The starter's header comment says, for example, `TPB (threads per block) is defined by the harness as 8. Do not redefine it.`

### 5.1 Lesson spec (`lesson.md`)

The learner is a competent programmer who has never written GPU code. Lessons are the most important deliverable. Write them like a great textbook chapter: concrete, building intuition before syntax, 600–1500 words (the later puzzles can run longer). Use this structure:

```markdown
# Puzzle NN: Title

> One-sentence hook: what you'll be able to do after this puzzle.

## The idea
Conceptual explanation. Mental model first. Diagrams.

## The CUDA you need
The exact syntax/API for this puzzle, with short code snippets (not the solution).

## Your task
Precise spec: signature, what each argument means, launch config the harness uses,
constants, the edge cases the tests hit. A small worked example (input → expected output).

## Things to think about
2–4 questions that lead toward the solution without giving it away.

## Going deeper   (optional)
Real-world relevance, performance notes, links to the CUDA Programming Guide sections.
```

Required content per lesson: at least one ```` ```diagram ```` block (Chapters 1–3) or an equivalent explanation. Puzzles 3–7 **MUST** include an ```` ```explorer ```` block. Mention compute-sanitizer from puzzle 3 onward when it's relevant.

**Custom fenced blocks the frontend renders (you implement them in §6):**

````markdown
```diagram
@ Each thread i reads a[i] and writes out[i]
threadIdx.x | 0  | 1  | 2  | 3
a           | 5  | 7  | 1  | 2
out         | !15| !17| !11| !12
```
````
- Each line is a row: `label | cell | cell ...`. A line starting with `@` is a caption. A line `---` adds vertical space.
- Cell prefixes: `!` = highlighted (accent colour), `~` = dimmed/out-of-bounds (hatched or red-tinted), `#` = secondary colour, `.` alone = empty cell.

````markdown
```explorer
{"grid": [3, 1], "block": [4, 1], "data": [1, 10], "title": "size = 10, TPB = 4"}
```
````
- An interactive thread explorer. Draw each block as a box containing its threads. Hovering (or tapping) a thread shows `blockIdx`, `threadIdx`, the computed global index/indices (`i = blockIdx.x * blockDim.x + threadIdx.x`; for 2D also `row`/`col`), and whether it maps to a valid element of `data` (`[rows, cols]`). It also highlights that element in a rendered data grid next to it. Threads that map outside the data are drawn in a warning style ("needs a guard"). Support 1D and 2D grids/blocks.

## 6. Frontend spec (`web/index.html`, `web/app.js`, `web/style.css`)

A single-page app with hash routing: `#/` (home) and `#/p/<id>` (puzzle). It talks only to the API in `server.py`. Keep it framework-free and readable: aim for well-organized vanilla JS in one or a few files, no build step.

**Home (`#/`)**
- A short intro: what this is, how scoring works (tests / sanitizer / perf), how to use the CLI as an alternative (`python3 pz.py check 3` edits `workspace/p03_guards.cu`).
- GPU card from `GET /api/gpu`.
- Chapters as sections. Each puzzle is a card: number, title, summary, concept tags, and a progress badge (unattempted / best score / ✔ solved). Show overall progress (solved / total).

**Puzzle page (`#/p/<id>`)**
- A collapsible left **sidebar** listing every puzzle grouped by chapter, with solved/score markers. The current puzzle is highlighted.
- The main area is split into two resizable columns (a draggable divider; remember the split in `localStorage` inside try/catch):
  - **Left: lesson.** The rendered markdown, then a **Hints** section (reveal one hint at a time), then **Solution** (a "Reveal solution" button → an inline confirm "Have you tried the hints? Reveal anyway" → fetches `/api/puzzle/<id>/solution` and shows it read-only with a "Copy into editor" button that also needs an inline confirm because it overwrites your code). Never use `alert`/`confirm`/`prompt`.
  - **Right, top: editor.** Shows the workspace file name. Buttons: **Run** (Ctrl/Cmd+Enter), **Reset to starter** (inline confirm), **Save** status ("saved"/"saving…"). Autosave via `POST /save` debounced 800 ms. Ctrl/Cmd+S saves.
  - **Right, bottom: results panel**, resizable vertically. Contents:
    - Score header: big total/100 and a breakdown bar (tests / sanitizer / perf). A "Solved!" state with a celebratory but tasteful treatment. Elapsed time.
    - Compile errors: the log in monospace, plus mark the error lines in the editor (gutter marker + line background), using `compile.diagnostics`.
    - Rules: ✔/✘ list.
    - Tests: an accordion; failing tests open by default. Each test shows its info (launch config), its checks (message), and for array checks a **diff grid**: expected vs actual side by side (or actual with mismatches highlighted, expected on hover), respecting `shape`/`origin` (show the row/column indices). The `bad` list goes below it. `shows` (inputs) render as small grids. `not_run`/`skipped` tests are greyed out with a reason.
    - Program output (`stdout`): kernel `printf` output in monospace.
    - Fatal / timeout message, prominently.
    - Sanitizers: each tool with clean/summary; reports in collapsible monospace blocks. Turn `your_code.cu:NN` references in reports into links that jump to that editor line.
    - Perf table: name, your ms, GB/s or GFLOP/s, the reference ms, ratio, and a tier badge (gold/silver/bronze/slow).
  - While running, show a progress state on the Run button and disable it. Prevent double runs.
- Prev/next puzzle navigation.

**Editor:** use CodeMirror 5 from cdnjs (`https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.16/codemirror.min.js`, `mode/clike/clike.min.js`, `addon/edit/matchbrackets.min.js`, CSS likewise) in `text/x-c++src` mode, with line numbers, 4-space indent, and bracket matching. **Fallback:** if `window.CodeMirror` is undefined after load (offline), use a `<textarea>` with a line-number gutter, Tab inserting 4 spaces, and the same API surface (`getValue/setValue/markLine/clearMarks/jumpTo`) behind a small adapter. Test the fallback by temporarily breaking the CDN URL.

**Markdown:** write a small renderer (no library). Support headings (with anchor ids), paragraphs, bold/italic, inline code, fenced code (with CUDA syntax highlighting: keywords, types, `__global__`/`__shared__`/`__syncthreads` etc. highlighted distinctly, numbers, comments, strings), the `diagram` and `explorer` fences, ordered/unordered lists (one nesting level), blockquotes, tables, links, images, horizontal rules. HTML-escape everything except what you generate. Raw HTML in markdown is not needed.

**Visual design:** a dark, focused "IDE" aesthetic with excellent typography. Use a system UI font for prose and a monospace font for code. Pick one accent colour, use green/red strictly for pass/fail, and amber for warnings. Lesson prose should run about 70ch wide at 16px with a comfortable line height. Everything must remain usable at 1280×720. At narrow widths (<900px) stack the panes vertically. Don't add gratuitous animation.

## 7. Puzzle catalogue

Every puzzle below gives its signature, launch configuration, tests, and specifics. "TPB" = threads per block. All arrays are `float` and row-major unless stated. Expected outputs are computed on the CPU inside `test.cu`. Points are suggestions.

### Chapter 1: Threads & Indexing

**p01_map** (done except `lesson.md`). `add_ten(float* out, const float* a, int size)`, `<<<1, size>>>`. Lesson: what a GPU is (many simple cores, throughput vs latency), host vs device, `__global__`, the launch syntax, `threadIdx.x`, and the fact that the harness handles `cudaMalloc`/`cudaMemcpy` for you (show what that code looks like so the learner knows).

**p02_zip.** `vector_add(float* out, const float* a, const float* b, int size)`, `<<<1, size>>>`. Tests: 4, 32, 1000. Lesson: multiple inputs, the elementwise pattern, why this is "embarrassingly parallel", memory-bound vs compute-bound (introduce lightly).

**p03_guards.** `add_ten_guarded(float* out, const float* a, int size)`, `<<<1, threads>>>` with threads > size: (size 4, threads 8), (size 100, threads 128), (size 1000, threads 1024). Must `check_guards`. Lesson: why launches round up, what really happens on an out-of-bounds write (nothing visible: silent corruption; reference the canary guards and `compute-sanitizer` — show a sample memcheck report), the `if (i < size)` guard, and the "early return is fine *here*" caveat (it won't be once `__syncthreads` appears). Explorer: grid [1,1], block [8,1], data [1,4].

**p04_map_2d.** `add_ten_2d(float* out, const float* a, int size)`: a `size×size` matrix, a single block `dim3(T, T)` with T > size: (size 2, T 3), (size 5, T 8), (size 30, T 32). Lesson: `threadIdx.y`, `dim3`, row-major flattening `row*size + col`, convention x = column, y = row (and why: coalescing teaser), and guarding both dimensions. Explorer 2D.

**p05_broadcast.** `broadcast_add(float* out, const float* a, const float* b, int size)`: `out[row][col] = a[col] + b[row]`, where `a` is a 1×size row vector and `b` a size×1 column vector. Single block `dim3(T,T)`, T > size: (2,3), (6,8), (31,32). Lesson: broadcasting (NumPy analogy), reading inputs of different shapes, how many times each input element is read (data reuse → motivates shared memory later).

**p06_blocks.** `add_ten_blocks(float* out, const float* a, int size)`, `<<<ceil(size/TPB), TPB>>>`, but TPB must vary per test, so pass it via the launch only (no `#define`): (size 9, TPB 4), (size 1000, TPB 128), (size 1<<20, TPB 256). Lesson: the 1024-thread-per-block limit, blocks/grids, `blockIdx`, `blockDim`, `gridDim`, the global index formula, blocks being scheduled independently onto SMs (no ordering between blocks), and choosing a block size. Explorer: grid [3,1], block [4,1], data [1,9].

**p07_blocks_2d.** `add_ten_2d_blocks(float* out, const float* a, int rows, int cols)`, non-square, 2D grid of 2D blocks: (rows 5, cols 7, block (3,3) → grid (3,2)), (rows 64, cols 48, block (16,16)), (rows 1000, cols 777, block (16,16)). Lesson: 2D grids, `ceil_div` in both dims, which dim maps to rows, the common transposed-index bug (make sure a test catches swapping rows/cols, which is why they're non-square). Explorer: grid [3,2], block [3,3], data [5,7].

### Chapter 2: Shared Memory & Cooperation

For all puzzles in this chapter: `"sanitizers": ["racecheck", "synccheck"]`, and a rule requiring `__shared__` (and `__syncthreads` where it applies). Keep the non-heavy tests small (racecheck is slow).

**p08_shared_reverse.** `block_reverse(float* out, const float* a, int size)`: reverse each TPB-sized chunk (`out[blk*TPB + t] = a[blk*TPB + (TPB-1-t)]`). `#define TPB 8`; size is a multiple of TPB: 8, 64, 8192. The intended solution loads `a` into `__shared__ float tile[TPB]`, calls `__syncthreads()`, then writes the reversed element. Lesson: the memory hierarchy (registers / shared / L2 / global; latencies and sizes for Ada, approximate), `__shared__` scope and lifetime (per block), what `__syncthreads` is (a barrier) and why reading another thread's write needs one. Show a racecheck report for the missing-barrier version. Test it: confirm that a version without `__syncthreads` makes racecheck flag hazards. If it doesn't, adjust the puzzle until it does; that's the pedagogical point.

**p09_pooling.** `pool3(float* out, const float* a, int size)`: `out[i] = a[i-2] + a[i-1] + a[i]` (missing terms = 0). `#define TPB 8`, `<<<ceil(size/TPB), TPB>>>`. Tests: 8, 20 (partial last block), 10000. Use `rand_ints` for exactness. The intended solution uses a shared tile of `TPB + 2` with a 2-element halo loaded from the previous block. Lesson: stencils, halos, data reuse (each input is read 3×), and loading a tile with some threads doing extra work.

**p10_dot_product.** `dot(float* out, const float* a, const float* b, int size)`: a single block, `#define TPB 256`, size ≤ TPB: 8, 200 (not a power of two), 256. `out` is 1 element. Rule: forbid atomics. The intended solution is a shared-memory tree reduction. Lesson: reductions, the tree pattern (draw it), sync inside the loop, why `__syncthreads()` must not sit inside a divergent `if`, and the zero-padding of threads ≥ size.

**p11_conv1d.** `conv1d(float* out, const float* a, const float* b, int a_size, int b_size)`: `out[i] = Σ_{j<b_size, i+j<a_size} a[i+j]·b[j]`. `#define TPB 8`, `#define MAX_CONV 8`, b_size ≤ MAX_CONV. Tests: (a 6, b 3) single block, (a 15, b 4) two blocks, (a 10000, b 7). Tolerance float; use `rand_ints`. The intended solution puts a shared tile of size `TPB + MAX_CONV - 1` (a right halo) plus `b` in shared. Lesson: convolution (as in CNNs and signal processing), right-side halos, loading the filter once per block.

**p12_prefix_sum.** `prefix_sum_block(float* out, const float* a, int size)`: inclusive scan, a single block, `#define TPB 256`, size ≤ TPB: 8, 100, 256. Rule: forbid atomics. The intended solution is Hillis–Steele with the read → sync → write → sync pattern (or double buffering). Lesson: what a scan is and why it matters (stream compaction, radix sort, allocation), Hillis–Steele vs Blelloch (work vs steps), and the classic in-place race. Show that racecheck catches the version without the inner sync.

**p13_prefix_sum_blocks.** Two kernels: `scan_blocks(float* out, const float* a, float* block_sums, int size)`, which scans each block and, if `block_sums != nullptr`, writes the block's total to `block_sums[blockIdx.x]`; and `add_offsets(float* out, const float* scanned_sums, int size)`, where block b>0 adds `scanned_sums[b-1]` to its elements. `#define TPB 256`. The harness does: `scan_blocks<<<nb,TPB>>>(out, a, sums, size)`; if nb > 1: `scan_blocks<<<1,TPB>>>(sums_scan, sums, nullptr, nb)` and `add_offsets<<<nb,TPB>>>(out, sums_scan, size)`. nb ≤ 256. Tests: 256, 1000, 65536 (heavy only if it's slow under racecheck). `rand_ints(0, 9)` for exactness. Lesson: hierarchical algorithms, kernel boundaries as global barriers (no grid-wide sync inside a normal kernel), and reusing a kernel recursively.

**p14_row_sum.** `row_sum(float* out, const float* a, int rows, int cols)`: one block per row (`grid = rows`), `#define TPB 256`, threads stride over the columns, then a shared reduction. Tests: (4, 6), (3, 1000), (512, 4096). Lesson: block-per-row mapping, the strided accumulation loop (a "block-stride" loop), and reductions along an axis (as in `torch.sum(dim=1)`).

### Chapter 3: Matrix Multiplication

**p15_matmul_naive.** `matmul_naive(float* C, const float* A, const float* B, int M, int N, int K)`: C (M×N) = A (M×K) · B (K×N). Block (16,16), grid (ceil(N/16), ceil(M/16)). Tests: 2×2×2, 17×33×9 (non-multiples), 256×256×256 (heavy is optional). Tolerance `atol 1e-3, rtol 1e-4` (inputs `rand_floats(-1,1)`). Lesson: indexing for matmul, counting the global memory traffic (2K loads per output), arithmetic intensity, and the roofline intuition.

**p16_matmul_tiled.** `matmul_tiled(...)`, the same signature. `#define TILE 16`, block (TILE, TILE). Tests: 16×16×16, 33×47×29, 128×96×64 (non-heavy), 512³ (heavy), and a heavy bench `"1024x1024x1024"` with `flops = 2·M·N·K`. Scoring 50/20/30. Rules: `__shared__`, `__syncthreads`. `naive.cu` = the p15 kernel renamed. Reference = a clean shared-memory tiled kernel (the thing the lesson teaches; register blocking is optional "going deeper" material). **Check that naive scores lower perf than the reference** on this GPU; if the difference is too small to separate tiers, increase the bench size or make the reference better. Lesson: tiling, the two `__syncthreads()` calls and why each is needed, boundary tiles, the traffic reduction factor, and a Going-deeper section on register tiling, vectorized loads, and tensor cores.

### Chapter 4: Warps

**p17_warp_sum.** `warp_sum(float* out, const float* a, int size)`: block 256, grid ceil(size/256); each warp sums its 32 consecutive elements (out-of-range = 0), and lane 0 writes `out[global_warp_id]`. The output length is ceil(size/32). Tests: 32, 100 (a partial warp), 1<<20. Rules: require `__shfl_(down|xor)_sync`, forbid `__shared__`. Lesson: warps (32 lanes, SIMT, independent thread scheduling since Volta), lane id, shuffles, the `0xffffffff` mask, and why every lane must participate (don't early-return before the shuffle; load 0 instead).

**p18_reduce_sum.** `reduce_sum(float* out, const float* a, int size)`: `out` is pre-zeroed (`DBuf<float>(1, 0.f)`). Block 256, grid `min(ceil(size/256), 1024)`, so a **grid-stride loop** is needed. Tests: 1000, 1<<20, (1<<24)+3 heavy + bench `"16M floats"` (bytes = 4·n). Expected computed in double, `atol = 1e-5·Σ|x|`. Scoring 50/20/30. Rules: require `atomicAdd`, require a shuffle. `naive.cu` = one `atomicAdd` per element. Lesson: grid-stride loops, a two-level reduction (warp shuffle → shared → one atomic per block), atomics and their cost, floating-point non-associativity (why results vary slightly between runs), and memory bandwidth as the speed limit (compute achieved GB/s vs the GPU's peak, ~672 GB/s on this card).

**p19_filter.** `filter_positive(float* out, int* count, const float* a, int size)`: write every `a[i] > 0` into `out` in **any order**. `*count` is pre-zeroed. Block 256, grid ceil. The checker sorts the first `*count` outputs and compares them with the sorted expected values, and checks the count. Tests: 10, 1000, 1<<20 heavy + bench. Scoring 50/20/30. Rule: require `__ballot_sync`. `naive.cu` = one atomic per positive element. Lesson: stream compaction, `__ballot_sync`, `__popc`, lane masks (`(1u << lane) - 1`), warp-aggregated atomics (the leader reserves space, then broadcasts it via `__shfl_sync`), and when order doesn't matter vs when it does (that needs a scan → reference p13).

### Chapter 5: Memory Performance

**p20_transpose.** `transpose(float* out, const float* in, int rows, int cols)`: `out` is cols×rows. `#define TILE 32`, `#define BLOCK_ROWS 8`; block (32, 8), grid (ceil(cols/32), ceil(rows/32)); each thread handles TILE/BLOCK_ROWS = 4 elements. Tests: 5×7, 33×65, 1000×777, heavy bench 4096×4096 (bytes = 2·4·n). Scoring 50/20/30. Rule `__shared__`; racecheck. `naive.cu`: a direct transpose. Lesson: coalescing (draw transactions), why naive transpose's writes are strided, tiling through shared memory, **bank conflicts** and the `[TILE][TILE+1]` padding trick, and achieved bandwidth vs a plain copy.

**p21_histogram.** `histogram(unsigned int* bins, const unsigned char* data, int size)`: 256 bins, pre-zeroed. Block 256, grid `min(ceil(size/256), 512)` (grid-stride). Tests: 100, 100000 uniform, 100000 skewed (90% one value: contention), heavy bench 1<<24 random + 1<<24 skewed (two bench names). Scoring 50/20/30. Rules: `__shared__`, `atomicAdd`. `naive.cu`: global atomics per element. Lesson: atomics, contention, privatization (a per-block shared histogram, then a merge), and the fact that the input distribution matters for performance.

### Chapter 6: Real Kernels

**p22_softmax.** `softmax_rows(float* out, const float* in, int rows, int cols)`: one block per row, 256 threads. Tests: 1×4, 4×1000 with values in [-100, 100] (overflows without max-subtraction), 7×257, heavy 1024×4096 bench (bytes = 2·4·n). Tolerance `atol 1e-6, rtol 1e-4`. Scoring 50/20/30. `naive.cu`: one thread per row. Lesson: softmax in ML, numerical stability (subtract the max), the three passes (max, sum of exp, normalize) built from block reductions (reuse p14/p17 ideas: warp shuffle + shared), `expf` vs `__expf`, and the online-softmax teaser (a single pass, which is the basis of FlashAttention).

**p23_wmma_gemm.** `wmma_gemm(const __half* A, const __half* B, float* C, int M, int N, int K)`: M, N, K are multiples of 16. Block 128 threads = 4 warps in a 2×2 arrangement; each warp computes one 16×16 C tile, so a block covers 32×32. Grid (ceil(N/32), ceil(M/32)); warps whose tile falls outside M/N must do nothing (tested by 48×80). test.cu includes `<mma.h>` before the user code. Tests: 16×16×16, 48×80×32, 256×256×256, heavy 2048³ bench (flops 2MNK). The reference is computed from half-rounded inputs in double; tolerance `atol 5e-2, rtol 1e-2`. Scoring 50/20/30. Rule: require `mma_sync`. `naive.cu`: scalar half→float FMA. Lesson: what tensor cores are, `nvcuda::wmma` fragments (matrix_a / matrix_b / accumulator), load/mma/store, layouts, half precision and mixed-precision accumulation, and pointers to `mma.sync` PTX / CUTLASS for going further.

## 8. Phases & checkpoints

Work in this order. At the end of each phase, run the listed checks and append a short status note to `docs/PROGRESS.md` (what's done, what was verified, any deviations from this plan and why).

1. **Phase 1: Chapter 1 + the p01 lesson.** p01–p07 complete. `python3 pz.py verify 1 2 3 4 5 6 7` all OK. Additionally, for p03 and p07, write deliberately buggy variants in the scratchpad (no guard; rows/cols swapped) and confirm they fail with helpful messages (guards / sanitizer / diff).
2. **Phase 2: the web app.** All of §6. Smoke test: start `python3 pz.py serve --port 8000`, fetch every API route with Python's urllib, and check that `index.html`, `app.js`, and `style.css` are served. Then manually check (by reading the code paths carefully) the flows: run with a compile error → the line is marked; run the starter → failing diff grids; run the solution → solved. If a headless browser is available, use it; otherwise state that the UI was not browser-tested.
3. **Phase 3: Chapter 2** (p08–p14), including the deliberate-race checks for p08 and p12.
4. **Phase 4: Chapters 3–4** (p15–p19) + the `naive.cu` verify extension.
5. **Phase 5: Chapters 5–6** (p20–p23).
6. **Phase 6: polish.** `README.md` (quick start, CLI, how scoring works, how to add a puzzle), `.gitignore`, a final `python3 pz.py verify` over everything (paste the output into PROGRESS.md), and a re-read of every lesson for accuracy and clarity.

## 9. Definition of done

- `python3 pz.py verify` prints `OK` for all 23 puzzles: solutions score ≥95 and are solved, starters compile and are not solved, and naive variants score lower perf than the reference.
- Every puzzle has a lesson that follows §5.1, 2–4 hints, and a commented solution.
- The web app implements §6, and the CodeMirror fallback works.
- No test is flaky: run `verify` twice and get the same OK/BAD outcome both times (perf numbers may wiggle; the tier thresholds are loose for that reason).
- `docs/PROGRESS.md` honestly documents the state, any deviations, and anything unverified.

## 10. Gotchas

- `#include "user_kernel.cu"` resolves via `-I build/<id>/<tag>`. Never put a `user_kernel.cu` file in a puzzle directory.
- The build cache is keyed on the hash of the code + test.cu + harness. Editing `test.cu` invalidates it automatically. The reference perf cache also hashes test.cu.
- Starters must compile without warnings that look like errors. Unused-parameter warnings are fine.
- `compute-sanitizer racecheck` only reports shared-memory hazards. Global-memory races aren't detected.
- `__syncthreads()` inside a branch that not all threads take = undefined behaviour or a deadlock (the runner reports a timeout). Guard the *work*, not the barrier. Lessons from p08 on must say this.
- Puzzles that `#define` a constant the user also defines get a redefinition error. Starters must not define the harness constants.
- Benchmarks: name them with the problem size, keep them `heavy`, and never bench in a non-heavy test.
- Keep the total runtime of `verify` for one puzzle under ~60 s (sanitizers are the slow part, so keep non-heavy sizes modest).
- GPU timings are noisy (this GPU also drives a display). That's why the tiers are coarse. Don't tighten them.
