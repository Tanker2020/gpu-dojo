# GPU Dojo

Learn GPU programming by writing real kernels and having them checked on your own GPU. GPU Dojo is a local web app
plus a command line with three parts:

- **CUDA Puzzles:** 23 puzzles in 6 chapters, from your first kernel to a tensor-core GEMM. Each has a written
  lesson, hints, a starter file, and an automatic checker that compiles your kernel with `nvcc`, runs it, runs it
  under `compute-sanitizer` and, for the performance puzzles, times it against a reference solution.
- **Triton Puzzles:** 16 puzzles in 6 chapters that teach the same ideas in [Triton](https://triton-lang.org)
  (Python `@triton.jit` kernels), from programs and masks to attention.
- **The arena (LeetCUDA):** 120 practice problems in the style of LeetCode, with a problem list, study lists,
  editorials, a performance tier for every accepted solution and a submission history. All problems take CUDA;
  Triton is available on a first set of problems and is being added to the rest.

Everything runs locally and offline. The lessons, problems, tests and solutions are original material; the puzzle
format is inspired by Sasha Rush's GPU-Puzzles and Modular's Mojo GPU puzzles.

**Status:** under active development. Triton covers 97 arena problems, and the first Metal puzzle (M01 Map)
and its runner are in place; more Metal puzzles and the Metal arena are next. The plans and build logs are in
[docs/](docs/README.md).

## Requirements

- An NVIDIA GPU. Everything was written and verified on an RTX 4070 Ti SUPER (compute capability 8.9). CUDA
  puzzle 23 needs tensor cores (Volta or newer).
- The CUDA toolkit with `nvcc` and `compute-sanitizer` on your `PATH` (or in `/usr/local/cuda/bin`, or set
  `CUDA_HOME`). Verified with CUDA 13.4.
- Python 3.9 or newer (developed with 3.12). The app itself uses the standard library only: there is
  nothing to `pip install` for the CUDA or Metal parts.
- For the Triton parts (optional): a separate Python environment with the pinned torch and triton from
  `arena_engine/requirements-triton.txt`, plus `gcc` and the Python headers (`Python.h`, from `python3-dev`).
  See [Triton setup](#triton-setup).
- A browser. The editor (CodeMirror, MIT licence) is bundled in `web/vendor/`, so no internet access is needed.

For the Metal track on an Apple Silicon Mac, follow **[docs/METAL_SETUP.md](docs/METAL_SETUP.md)**.
Only the Xcode command line tools are needed; the learner's `.metal` source is compiled by Metal at run time.

## Quick start

```
python3 pz.py serve
```

Open <http://127.0.0.1:8000>. Pick a puzzle or an arena problem, read the lesson, write the kernel in the editor and
press **Run** (Ctrl/Cmd+Enter). Your code autosaves to `workspace/`. Use `--port` and `--host` to change where it
listens (`python3 pz.py serve --port 9000`). The server has no authentication and compiles and runs the code it
receives, so keep it on `127.0.0.1`.

The editor autocompletes document words, a generated Triton/CUDA dictionary (`web/hints_data.js`) and the current
problem's names (Ctrl-Space opens it manually), and shows live checks from `POST /api/lint`: Triton syntax/rules and
undefined-name warnings on every pause, plus an nvcc compile check for CUDA after a short idle. The compile check never
runs on the GPU, reuses its own cache under `build/live-lint/`, and is skipped while a judge run is in progress; the
small **Compile check** toggle next to the status text turns it off and leaves the static checks on.

`python3 pz.py doctor` tells you what this machine can run (CUDA, Triton, Metal) and how to fix what is missing.

## Command line

```
python3 pz.py list                          # all puzzles with your best score and solved marks
python3 pz.py check 3                       # check workspace/p03_guards.cu (created from the starter on first use)
python3 pz.py check p03_guards              # same, by full id
python3 pz.py check 3 --file mine.cu        # check any file
python3 pz.py check 3 --no-sanitize         # skip compute-sanitizer (faster while iterating)
python3 pz.py check 7 --track triton        # a Triton puzzle
```

The first `check` of a puzzle copies the starter into `workspace/` and tells you so. Edit that file in your own
editor and run `check` again; the web app and the CLI share the same files and the same progress record
(`workspace/progress.json`), so you can mix them. The exit status is 0 when the puzzle is solved.

Compiler errors are reported against `your_code.cu` with your own line numbers, and sanitizer reports use the same
name, so `your_code.cu:23` always means line 23 of your file (the web app turns these into links that jump to the
line).

## How scoring works

Every check runs this pipeline: static rules, compile, tests, sanitizers, performance (if the puzzle has any),
score. The score is out of 100.

| part | what it measures |
|---|---|
| **tests** | Each test has a point value; you earn the points of the tests you pass. The checker also detects out-of-bounds writes with guard zones around output buffers. |
| **sanitizer** | CUDA only. All-or-nothing. `compute-sanitizer memcheck` always runs (invalid memory accesses); `racecheck` (shared-memory data races) and `synccheck` (bad barrier use) run on the puzzles that use shared memory. You only get these points if every test passes and every tool reports no problems. |
| **perf** | Perf puzzles only. Your median kernel time is compared with the **reference solution timed on your own GPU** (cached in `build/`). Ratio to the reference: up to 1.15x is **gold** (100% of the perf points), up to 1.6x **silver** (75%), up to 2.5x **bronze** (50%), up to 5x **slow** (25%), beyond that 0. Only awarded when all tests pass. |

Default split is 70 tests / 30 sanitizer / 0 perf; perf puzzles use 50 / 20 / 30. Some puzzles have **rules**
(for example "must use `__shared__`" or "must not use atomics"). They are checked on your source with comments
and strings removed, and breaking one halves your score. A puzzle counts as **solved** when every test passes,
all sanitizers are clean and no rule is broken. Performance tiers are deliberately coarse, because GPU timings
are noisy.

Sanitizer runs are much slower than normal runs, so large tests are marked heavy and skipped under the
sanitizer, which means the sanitizer sees only the small tests. Small tests with multiple blocks are where
races show up.

## The puzzles

### CUDA

**Chapter 1: Threads & Indexing**
1. Map: your first kernel, one thread per element
2. Zip: two inputs, and what "memory-bound" means
3. Guards: more threads than data, and out-of-bounds writes
4. Map 2D: 2D thread blocks and row-major indexing
5. Broadcast: inputs of different shapes
6. Blocks: a grid of blocks, global thread index
7. Blocks 2D: a 2D grid of 2D blocks on a non-square matrix

**Chapter 2: Shared Memory & Cooperation**
8. Shared Reverse: `__shared__` and `__syncthreads()`
9. Pooling: a sliding window with a halo
10. Dot Product: tree reduction
11. 1D Convolution: right-hand halo, filter in shared memory
12. Prefix Sum: Hillis-Steele scan and the in-place race
13. Prefix Sum Across Blocks: hierarchical scan, kernel boundaries as barriers
14. Row Sum: one block per row, block-stride loop

**Chapter 3: Matrix Multiplication**
15. Naive Matrix Multiply
16. Tiled Matrix Multiply (perf)

**Chapter 4: Warps**
17. Warp Sum: shuffles
18. Reduce Sum: grid-stride loop, warp + block + atomic (perf)
19. Filter: ballot, popcount, aggregated atomics (perf)

**Chapter 5: Memory Performance**
20. Transpose: coalescing and bank conflicts (perf)
21. Histogram: contention and privatization (perf)

**Chapter 6: Real Kernels**
22. Softmax: numerically stable, block reductions (perf)
23. Tensor Core GEMM: WMMA (perf)

### Triton

| chapter | puzzles |
|---|---|
| Programs and blocks | 1 Map, 2 Zip, 3 Masks, 4 2D map |
| Shapes inside a block | 5 Broadcast, 6 Block size |
| Reductions and scans | 7 Reductions, 8 Pooling, 9 Prefix sum |
| Matrix multiplication | 10 Dot on a tile, 11 Tiled matmul, 12 Compiler knobs |
| Atomics | 13 Histogram |
| Real kernels | 14 Softmax, 15 Layer norm, 16 Attention |

Triton puzzles are checked the same way, except that there is no sanitizer step: the checker runs your kernel in
the Triton environment, compares the results and times it against the reference.

## The arena (LeetCUDA)

The arena has 120 problems in the style of LeetCode, with a problem list, study lists (`#/arena/lists/<list>`),
editorials, a reference-timing tier for each accepted solution and a submission history. Open it from the web app,
or use the command line:

```
python3 pz.py arena list                          # all problems; --difficulty hard, --tag reduction to filter
python3 pz.py arena run 57                        # run the examples of problem 57 (number or slug: "rope")
python3 pz.py arena submit rope                   # judge against all tests (verdict, runtime, tier vs the reference)
python3 pz.py arena submit 57 --file my.cu        # judge any file instead of the saved draft
python3 pz.py arena submit 1 --lang triton        # judge the Triton draft (workspace/<slug>/triton.py)
python3 pz.py arena verify                        # maintainers: check every problem (solution, naive, alternatives, tests)
python3 pz.py arena verify 57 88 -v               # selected problems, details of failures
python3 pz.py arena verify --lang triton --strict # maintainers: the Triton versions; --strict fails on missing ones
```

The first `run` or `submit` copies the starter to `workspace/<slug>/cuda.cu` (or `triton.py`); the web app uses
the same file. `arena verify` exits with 0 only if every problem is OK. A full CUDA run takes roughly 30 to 45
minutes.

There are three kinds of problem. A **kernel** problem asks for a `solve(...)` function that launches your kernels
(the judge generates the inputs and compares with a reference). A **program** problem asks for a whole host-side
routine (allocation, transfers, streams, batching) and is also judged on resources such as peak device memory or
bytes copied. A **design** problem asks for a stateful C-style API (`create`, operations, `destroy`) that the judge
drives with a sequence of operations, and the system design lists collect these. Program and design problems are
CUDA only.

Verdicts: **Accepted** (submit) or **Passed** (run), **Compile Error**, **Wrong Answer**, **Runtime Error**,
**Time Limit Exceeded**, **Memory Error** and **Race Detected** (from `compute-sanitizer`), and, for program and
design problems, **Resource Limit Exceeded** and **Memory Leak**. An accepted kernel also gets a performance tier
(gold, silver, bronze, slow) from its runtime against the reference on your GPU.

**Triton in the arena.** Pick the language in the editor's language menu. A Triton solution is a Python
`solve(...)` that receives torch CUDA tensors and Python numbers and must compute the answer with `@triton.jit`
kernels it launches. Python code outside the kernels may only query shapes and allocate scratch buffers; it may not
compute with the problem's tensors (no torch math, no arithmetic, indexing or builtins such as `sum` on them).
Each problem's description lists exactly what is allowed. Some problems are marked *adapted* (the task is the same
but the CUDA-specific technique in the editorial does not apply), and a few, such as the tensor-core ones, are
CUDA only. Triton has no sanitizer, so the memory check is partial: guard zones around outputs only.

**Honor system:** this is a learning tool, not a contest sandbox. Code runs in the same process as the judge, so a
determined user can get around the checks: the resource tracking of program and design problems does not see
`cudaMemcpyToSymbol`, `cudaHostRegister` or the driver API, a kernel that modifies an input is not detected, and a
solution can cache its output between benchmark calls.

## What can this machine run? (`pz.py doctor`)

The app tests what the machine can really do by running the tools, not by guessing from the operating system:
CUDA (`nvcc`, `nvidia-smi` lists a GPU; `compute-sanitizer` is reported separately), Triton (the environment in
`PZ_TRITON_PYTHON` runs `import torch; torch.cuda.is_available()`, and `gcc` and `Python.h` exist) and Metal
(macOS on Apple Silicon, `xcrun` finds the Metal compiler, a Metal device is listed). The checks run once when the
server starts, in the background, and again when you press "Check again" on the landing page; the answer is also at
`GET /api/system` (add `?refresh=1` to re-check). On a language the machine cannot run, lessons and editing still
work, and Run and Submit are disabled with the reason and the fix.

```
python3 pz.py doctor          # plain text: what can run, why not, how to fix it (paste this when asking for help)
python3 pz.py doctor --json
```

### Triton setup

Create a virtual environment outside the project and install the pinned packages into it:

```
python3 -m venv ../../toolchains/triton-venv
../../toolchains/triton-venv/bin/pip install -r arena_engine/requirements-triton.txt
```

Settings (all optional): `PZ_TRITON_PYTHON` (the environment's python, default
`../../toolchains/triton-venv/bin/python` relative to this folder), `PZ_TRITON_CPATH` (directories with `Python.h`
if `python3-dev` is not installed), `PZ_TOOLCHAINS`, `PZ_TRITON_CACHE`. Run `pz.py doctor` afterwards to confirm.

## Troubleshooting

- **"unknown" GPU, or every run fails with a CUDA error about no device:** run `nvidia-smi`. The checker needs a
  working NVIDIA driver and a GPU; there is no CPU fallback.
- **`nvcc` not found / compile fails immediately with a missing-file error:** make sure `nvcc --version` and
  `compute-sanitizer --version` work in the shell that starts `pz.py`. If CUDA is not on `PATH`, either add
  `/usr/local/cuda/bin` or set `CUDA_HOME=/path/to/cuda` (the runner looks in `$CUDA_HOME/bin`).
- **Wrong or unsupported architecture:** the runner compiles with `-arch=native`, which needs a recent `nvcc`. To
  target a specific GPU set `PZ_ARCH`, e.g. `PZ_ARCH=sm_86 python3 pz.py serve` (it is passed as `-arch=$PZ_ARCH`).
  Puzzle 23 needs `sm_70` or newer.
- **Triton is shown as unavailable:** run `python3 pz.py doctor`; it names the missing piece (environment, torch
  without CUDA, `gcc`, or `Python.h`) and the fix.
- **"Timed out after 30s":** your kernel probably never finishes: an infinite loop, or a `__syncthreads()` that not
  every thread of the block reaches (put barriers outside `if`s, guard the work instead). Tests are shown as "not
  run" and sanitizers are skipped in this case.
- **"racecheck timed out":** racecheck gets 60 s. Hitting that normally means your kernel produces a flood of
  hazards, usually a missing or misplaced `__syncthreads()`. Fix what the other output tells you and run again.
- **Timings look different from the lessons:** the lesson numbers were measured on an RTX 4070 Ti SUPER. The tiers
  compare against the reference *on your GPU*, so your score is not affected. If the GPU is also driving a display
  or is busy, timings wobble; just run again.
- **Start over:** remove the files you want to reset from `workspace/` (this deletes your saved code and progress,
  so do it by hand and never from scripts). `build/` is a cache and can be deleted at any time; the reference
  timings are measured again on the next run.

## Layout

```
pz.py                    CLI: serve | list | check | verify | lint-lessons | arena | doctor
server.py                stdlib HTTP server + JSON API, serves web/
web/                     the single-page app (plain HTML/CSS/JS, no build step; CodeMirror in web/vendor/)
checker/harness.cuh      C++ test harness every CUDA test.cu includes (namespace pz)
checker/runner.py        compile -> run -> sanitize -> perf -> score (RUNNERS maps a track to its runner)
checker/triton_rules.py  static rules for Triton code (puzzles and arena)
checker/tracks.py        the track table: puzzles/ (CUDA), puzzles_triton/, puzzles_metal/ and their saved-file rules
checker/system.py        the system detector behind /api/system and pz.py doctor
puzzles/pNN_slug/        one directory per CUDA puzzle (see below)
puzzles_triton/tNN_slug/ one directory per Triton puzzle; puzzles_metal/ is empty for now
learning/                shared lesson material
arena/                   the arena: problems/<NNN-slug>/ (meta.json, cuda/, triton/), tags.json, lists.json
arena_engine/            arena spec validation, judge, languages, test cache (arena_cli.py, arena_api.py: CLI and API)
tests/                   unit tests (python3 -m unittest discover -s tests, no GPU needed) and browser tests
docs/                    plans, build logs and the teaching guide (see docs/README.md)
workspace/               generated: your code and progress (not in git)
build/                   generated: binaries, test cache and reference timings (not in git)
```

**Workspace rule for maintainers:** `workspace/` holds your saved code and progress and must never be deleted or
overwritten by test runs. Any script or test that runs `pz.py` must set `PZ_WORKSPACE` (and, for Triton,
`PZ_TRITON_CACHE`) to a scratch directory first, for example `PZ_WORKSPACE=/tmp/pz_ws python3 pz.py arena verify`.


## Adding a puzzle (for maintainers)

Create `puzzles/pNN_slug/` (the number is used for ordering and for `pz.py check N`) with:

| file | content |
|---|---|
| `meta.json` | see below |
| `lesson.md` | the lesson: `# Puzzle NN: Title`, a `>` hook line, then "The idea", "The CUDA you need", "Your task", "Things to think about", optionally "Going deeper". Custom fenced blocks: `diagram` and `explorer` (see existing lessons). |
| `starter.cu` | header comment (task, constants the harness defines, launch config) and the kernel signature with a `// FILL ME IN` body. Must compile and must NOT solve the puzzle. Do not define the harness constants here. |
| `solution.cu` | the commented reference solution. For perf puzzles it also sets the "gold" time. |
| `naive.cu` | perf puzzles only: a correct but slow kernel; `verify` asserts it scores strictly less perf than the reference. |
| `test.cu` | the tests (harness API below). |

**meta.json**

```json
{
  "title": "Shared Reverse",
  "number": 8,
  "chapter": "Shared Memory & Cooperation",
  "summary": "One line shown on the card.",
  "concepts": ["__shared__", "__syncthreads"],
  "hints": ["vague", "more specific", "close to the answer"],
  "rules": [{"desc": "uses shared memory (__shared__)", "pattern": "__shared__", "require": true}],
  "sanitizers": ["racecheck", "synccheck"],
  "scoring": {"tests": 50, "sanitizer": 20, "perf": 30},
  "nvcc_flags": []
}
```

`rules`, `sanitizers` (memcheck always runs), `scoring` (default `{"tests":70,"sanitizer":30,"perf":0}`) and
`nvcc_flags` are optional. A rule's `pattern` is a regex run on the user's source with comments and string
literals removed; `require: false` makes it a "must not contain" rule. Puzzles with the same `chapter` string are
grouped together on the home page.

**test.cu** layout (the order matters):

```cpp
#include "harness.cuh"
#define TPB 8                  // constants the user's kernel may use, BEFORE the include
#include "user_kernel.cu"      // the runner writes the submission here (reported to users as your_code.cu)

static void run_case(int size) { ... }

int main(int argc, char** argv) {
    pz::add_test("size = 8, TPB = 8", 30, [] { run_case(8); } /*, heavy = false */);
    return pz::run_all(argc, argv);
}
```

Harness API summary (`checker/harness.cuh`):

| call | purpose |
|---|---|
| `pz::add_test(name, points, fn, heavy=false)` | register a test. `heavy` tests are skipped under compute-sanitizer: set it for big sizes and for every test that calls `bench`. Points are normalised. |
| `pz::DBuf<T> d(n)` / `(n, value)` / `(hostvec)` | device buffer: uninitialised (filled with garbage), filled, or copied from the host. `.ptr()`, `.host()`, `.upload(v)`. |
| `pz::sync("what")` | `cudaGetLastError` + `cudaDeviceSynchronize`, throws with a friendly hint. Call after every launch. |
| `pz::expect_close(label, got, exp, rows, cols, atol, rtol)` / `expect_equal(...)` / `expect_true(label, cond, msg)` | checks. `rows`/`cols` only shape the displayed diff. |
| `pz::check_guards(dbuf, "out")` | detects out-of-bounds writes with canary zones (off under the sanitizer, so memcheck sees exact bounds). Call for every output. |
| `pz::show(label, vec, rows, cols)`, `pz::launch_info(grid, block, smem)`, `pz::info(k, v)` | information displayed next to the test. |
| `pz::bench(name, bytes, flops, lambda)` | median of 30 launches. Only runs when the tests passed and perf is enabled. `name` is the key used to match the reference. |
| `pz::arange`, `rand_floats(n, lo, hi, seed)`, `rand_ints(n, lo, hi, seed)`, `ceil_div` | data helpers; always use fixed seeds. |

Guidelines that the existing puzzles follow:

- Keep non-heavy test sizes small. Sanitizers run 10-100x slower, and a buggy kernel with a huge number of
  shared-memory hazards can make racecheck run for minutes (see the p20 test for how this was handled).
- Perf benchmarks should have a working set clearly larger than the GPU's L2 cache (48 MB on the development GPU),
  otherwise you measure the cache. Memory-bound puzzles use 64 MB or more per array pass.
- For reductions and scans use small integers (exact in float) or a tolerance computed from a double reference.
- Never weaken a test to make a solution pass. Write tests that catch the typical bug (for instance, a test whose
  data makes a wrong max-initialisation or a missing grid-stride loop fail).
- A comparison point such as "naive is slower than the reference" must hold on the development GPU with a margin;
  `verify` enforces it.

**Verify**

```
python3 pz.py verify              # every puzzle
python3 pz.py verify 8 12 -v      # selected puzzles, show details of failures
```

For each puzzle `verify` checks that the solution is solved and scores at least 95, that the starter compiles
and is not solved, and, if `naive.cu` exists, that it passes all tests and scores strictly lower perf than the
solution. Run it twice, the second time after deleting `build/ref_perf.json`, to make sure the outcome does not
depend on cached reference timings. Typical run time is about a minute per slow puzzle; a full run takes
several minutes.
