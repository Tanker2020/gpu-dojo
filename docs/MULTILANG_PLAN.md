# Triton, Metal and Visual Teaching: Implementation Plan

For the agents building this, one phase at a time. Read this file, then the phase you were given. The orchestrator reviews every phase before starting the next one.

## 1. Goal

1. **Triton Puzzles** and **Metal Puzzles**: guided tracks of their own, next to CUDA Puzzles.
2. **Teaching that is easy to read**: plain, short, and with every technical term defined (section 5).
3. **Visuals in every lesson**: animated and interactive, in all three tracks, so the 23 CUDA lessons are upgraded too (section 6).
4. **Triton and Metal solutions for kernel problems** in the practice bank.

Out of scope: Program and Design problems stay CUDA-only, because they are about the CUDA host API.

## 2. Rules for every agent

- Never delete or write to `workspace/`: it holds the owner's saved code. Before any `pz.py` command or server start, `export PZ_WORKSPACE=<your scratch dir>`.
- The owner's server is running from this project. Find it with `ps`, and never kill or restart it. Kill only processes you started, by PID. The orchestrator gives you your own ports.
- The app stays Python stdlib with no build step. Triton and torch live only in the separate environment (section 4), and only the judge's child process uses them.
- Front-end code is plain JS and SVG with no external libraries or CDN links. The app must work offline.
- Never mark something as verified unless you ran it. Label estimates as estimates.
- Use real measurements. Do not slow a naive solution artificially, and do not invent numbers for a visual.
- Run long checks in the background and wait for them before your final report.
- Existing CUDA puzzle ids, problem slugs, routes (`#/puzzles`, `#/arena`) and saved files keep working unchanged.

## 3. Decisions

| # | Decision | Status | Default |
|---|---|---|---|
| D1 | How Metal runs | Decided by owner | No remote judge and no SSH. The app runs on whatever machine starts it, and a system detector says which tracks can run there (section 9). Metal runs locally on the owner's Apple Silicon Mac |
| D2 | New name for "LeetCUDA", now that it covers three languages | Decided by owner | "GPU Arena". Platform stays "GPU Dojo" |
| D3 | How performance tiers work across languages | Decided | Each language is compared with its own reference on the same machine |
| D4 | One source of test data for all languages | Decided | The existing C++ `reference.h` and generators (section 8) |
| D5 | Rewrite the CUDA lessons or only add visuals | Decided | Rewrite the prose too, after the owner approves the pilot in phase V1 |

**What D1 means for Metal.** Metal runs only on Apple hardware, and agents work on a Linux machine with an NVIDIA card, so they cannot run Metal code. Metal content is therefore written here and marked **unverified** until the owner runs `pz.py verify --track metal` on the Mac. That command writes `verified_on` records (Mac model, date, result) that travel with the project. The UI labels anything without a record "not yet verified". Failures reported from the Mac come back to an agent to fix.

**D2 mechanics.** Display names are in `web/config.js`. Also change the data string "LeetCUDA 50" in `arena/lists.json` (to "Core 50", keeping the id `leetcuda-50`), `inspired_by` if shown, and the README. Internal names such as `arena` already don't mention the language.

## 4. Phases

Each phase is one agent. **Stop means the orchestrator checks in with the owner before continuing.**

| Phase | Work | Done when |
|---|---|---|
| **T0** Triton spike | Set up the environment, run the experiments in section 7.1, record the results in `docs/MULTILANG_PROGRESS.md` | Every question in 7.1 has a measured answer. Stop if Triton cannot run reliably on this GPU |
| **E1** Tracks and detector | Multi-track puzzle engine, system detector, language support in the UI and API, editor mode per language (section 9) | All 23 CUDA puzzles and 120 problems still verify; old saved files still load; landing page shows what this machine can run; detector tests pass for simulated Linux+NVIDIA, Mac and neither |
| **V1** Visual kit and pilot | Components in section 6, `docs/TEACHING_GUIDE.md` from section 5, lesson lint, rewrite of p01, p08 and p16 | Lint and browser checks pass. **Stop: the owner reviews these three lessons** |
| **V2** CUDA lessons | Rewrite the other 20 lessons in batches of about 7, one agent per batch | Each lesson passes lint and the cold-reader test; `pz.py verify` still 23/23 |
| **T1** Triton checker | Puzzle runner, harness, verdicts (section 7.2), puzzles T01–T03 | Solutions pass, deliberate bugs fail, tiers are stable over 10 runs |
| **T2** Triton puzzles | Remaining puzzles in section 7.3, in batches of about 6 | Same as T1, plus lint and the cold-reader test |
| **A1** Arena for Triton | Test-data export, Triton driver, triage of all 100 kernel problems, 10 pilot problems (section 8) | Pilot verifies twice; every kernel problem has a triage status |
| **A2** Arena rollout | Triton files for the rest, in batches of about 20 | Full verify passes twice across all languages |
| **M0** Metal runner | Local Metal runner and Mac setup instructions (section 10) | Code review here, then **stop: the owner runs a first kernel on the Mac and reports the result** |
| **M1** Metal puzzles | Track in section 10.3 | Lint and cold-reader pass here; all puzzles marked unverified until the owner runs verify on the Mac |
| **M2** Arena for Metal | Same process as A1 and A2 | Owner's full Metal verify on the Mac passes twice, or failures are listed |
| **Z** Finish | Apply D2, README, final verification of everything | All verify runs pass twice; nothing marked unverified without saying so |

V and T can run in either order after E1. V1 comes first because the Triton lessons should be written to the approved standard.

## 5. Teaching standard

The agent in V1 turns this into `docs/TEACHING_GUIDE.md`, and every lesson follows it.

**Writing**

- Teach one idea per lesson, and state it in the first two sentences.
- Show before telling: a picture or small example comes first, then the rule.
- Write short sentences, usually under 20 words, and short paragraphs of up to 3 sentences.
- Define each technical term in one plain sentence the first time it appears, and link it to a shared glossary afterwards.
- Avoid metaphors, sales language and filler. Banned: "simply", "just", "powerful", "under the hood", "the price of admission", "blazing", "seamless", "leverage", "hello world".
- Back any performance claim with a number measured on this machine, or label it as an estimate.
- Keep the prose under 600 words, excluding code. Move anything optional into a collapsed "Going deeper" section.

**Lesson shape**

1. **What you will be able to do**: one sentence.
2. **See it**: an interactive visual of the idea.
3. **The idea**: the shortest correct explanation.
4. **The code you need**: only the new syntax, with each part explained.
5. **Your task**: exact inputs, outputs and limits.
6. **Common mistakes**: two or three, each with its symptom.
7. **Going deeper** (optional, collapsed).

**Example of the rewrite**

Current p01 opening:

> The price of admission is that you must describe your problem as *the same small program applied to many pieces of data*.

Target:

> A GPU runs the same function thousands of times at once. Each copy is called a **thread**. Each thread gets its own number, and it uses that number to pick which element to work on.

**Checks**

- **Lint** (`pz.py lint-lessons`): word limit, banned words, sentence length warnings, required sections, at least one interactive visual, and glossary terms defined.
- **Cold-reader test:** a fresh subagent with no other context reads only the lesson, then attempts the puzzle. It reports each place it got confused, and the author fixes the lesson. A failed attempt counts as a lesson bug unless the report shows otherwise.
- **Accuracy check:** the code in the lesson compiles, and each claim about behaviour was run.

## 6. Visual kit

Add `web/viz/` with one small JS file per component, and a new Markdown block that the existing renderer in `web/markdown.js` dispatches on, next to `diagram` and `explorer`:

````
```viz
{"type": "thread-grid", "threads": 32, "blockSize": 8, "highlight": "i % 2 == 0"}
```
````

A lesson author writes only JSON, never JS.

**Every component must:**

- have play, pause, step forward and back, and reset, if animated;
- show the current state in text as well as colour, and work by keyboard;
- start paused, and respect `prefers-reduced-motion`;
- use the theme's CSS variables, in both light and dark;
- fit at 360 px width without the page scrolling sideways;
- use neutral labels supplied per language: `threadIdx.x`, `tl.program_id` and `thread_position_in_grid` all map to the same picture;
- fail with a visible message on bad JSON, without breaking the rest of the lesson.

**Components, first set:**

| Component | Shows | Used by |
|---|---|---|
| `thread-grid` | Which thread or block owns which element; sliders change the block size | Map, blocks, 2D |
| `memory-path` | Host RAM, device memory, cache and shared memory, with data moving and timing per level | Copies, tiling, shared memory |
| `step-kernel` | Code and data side by side: stepping highlights a line and the values it changes | Most kernels |
| `race` | Two threads interleaving on one value; the user reorders steps and sees the lost update | Atomics, barriers |
| `tile-walk` | Cache hits and misses for a naive against a tiled traversal, with a live counter | Matmul, stencils |
| `scan-tree` | How prefix sums and reductions combine values in stages | Scans, reductions |
| `warp-lanes` | 32 lanes with masks, shuffles and divergence | Warp puzzles |
| `chart-measured` | Bars from real measurements stored in the lesson's data | Performance claims |

Keep the existing `explorer` and `diagram` blocks and build on them. Add a component only when a lesson really needs it, and give each a demo page at `#/viz-demo` for review.

The visual must show the real mechanism. If a counter or timing is simulated, the component says "simulated".

**Testing:** a headless Chrome script (see `scratchpad/cdp.py`) opens each lesson at desktop and 360 px, in both themes, steps every visual, and fails on any JS error or sideways scrolling. Screenshots go to the scratchpad for the orchestrator.

## 7. Triton Puzzles

### 7.1 Spike (T0)

Known so far: `pip` and `ensurepip` are missing, `pypi.org` and `download.pytorch.org` are reachable, disk has 881 GB free, Python is 3.12.3, the driver is 615.71.09, and Triton 3.9.0 has a matching Linux wheel.

Install into `/root/Cuda_Code/toolchains/triton-venv`, outside the project so other projects can reuse it: `python3 -m venv --without-pip`, then fetch `pip.pyz` from `bootstrap.pypa.io`. Pin exact versions in `arena_engine/requirements-triton.txt`. Pick the newest torch build that works with this driver. The app finds the environment through `PZ_TRITON_PYTHON`, and if it is missing the Triton tracks say so instead of failing.

Measure and record:

1. A Triton kernel runs on this GPU and gives correct results.
2. Time to import torch and triton, and time to compile a kernel. If a fresh process per submission is too slow, say so. Do not add a long-lived process until measurements justify it.
3. Whether Triton's on-disk cache is safe to keep, and how to point it at a scratch directory so tests and runs stay isolated.
4. Timing stability: 10 runs with `torch.cuda.synchronize()` around the timed region, compile excluded.
5. Effect of the desktop's GPU use on results.
6. What out-of-bounds access does: can guard regions around buffers catch it, as the CUDA harness does? Can `compute-sanitizer` run on a Python process usefully? Do not assume either.
7. What a hung Triton kernel does, and whether `runner._run` (which kills the process group) still cleans it up.
8. Which features exist in the installed version: `tl.program_id`, `tl.arange`, `tl.load` masks, `tl.dot`, `tl.cumsum`, `tl.atomic_add`, `num_warps`, `num_stages`, `triton.autotune`. Base the puzzle list on the real result.

**Results (T0, go):** torch 2.15.0+cu134 and triton 3.9.0, pinned in `arena_engine/requirements-triton.txt`; 5.5 GB venv. Details are in `docs/MULTILANG_PROGRESS.md`. Triton needs `Python.h` and gcc at run time. This machine has no python3-dev, so headers are in `/root/Cuda_Code/toolchains/pyheaders` and the app must set `CPATH` for the child. Also set `TRITON_DEFAULT_FP_FUSION=1` and `TRITON_CACHE_DIR`, with separate cache dirs for the app and for tests. A fresh process takes about 2 s, which is acceptable; no long-lived worker.

### 7.2 Checker (T1)

**Findings that override the text below:**

- **Race Detected does not exist for Triton.** A racy histogram gave no sanitizer report; only the wrong answer shows it.
- **Memory Error is partial.** Canaries on output buffers catch near writes, very far accesses become Runtime Error, and reads and small overruns go unchecked. Under `PYTORCH_NO_CUDA_MEMORY_CACHING=1`, memcheck catches large overruns only. The UI says exactly this.
- **Compile step.** Triton compiles at first launch, so the harness forces one first launch to separate Compile Error from Runtime Error. Reported lines are relative to the kernel function: add its first line. User code must be a real file, because `@triton.jit` fails on `exec`.
- **Timing.** Warm up first, because the GPU idles at 210 MHz. Time many launches per measurement for small kernels, where Python launch cost dominates.
- **`device_print`** prints into the harness's stdout, so events need a marker the parser can separate from noise.

Each user submission runs in its own Python child process through `runner._run`, under a timeout. A small harness (`checker/harness_triton.py`) emits the **same event protocol** as `harness.cuh`, so `parse_harness_output`, the results UI and the judge stay the same.

Verdicts: Compile Error covers syntax errors and Triton compile errors, with paths cleaned. Runtime Error, Wrong Answer and Time Limit stay. **Memory Error and Race Detected are available only if the spike shows a reliable way to detect them.** If not, the UI says "not checked in Triton" and never implies a clean result. Lessons must teach this difference honestly.

User code runs with the owner's permissions, as CUDA submissions do. This is a local, single-user tool; don't expose it beyond that without a redesign.

Static rules: forbid importing higher-level torch ops for the actual computation (e.g. `torch.matmul` in a matmul puzzle), or the puzzle teaches nothing. The rule check must use Python's `ast`, not regexes.

### 7.3 Puzzle list (subject to the spike)

| # | Puzzle | New idea |
|---|---|---|
| T01 | Map | `@triton.jit`, `tl.program_id`, blocks of elements instead of threads |
| T02 | Zip | Pointers, strides, launch grid |
| T03 | Masks | The array tail: `tl.arange` with a load mask |
| T04 | 2D map | 2D grid, row and column ids, offsets |
| T05 | Broadcast | Shapes inside a block |
| T06 | Block size | What `BLOCK_SIZE` changes; visual with real timings |
| T07 | Reductions | `tl.sum`, per-block results |
| T08 | Pooling | Sliding windows with a stencil and masks |
| T09 | Prefix sum | `tl.cumsum` and combining blocks |
| T10 | Dot product | `tl.dot` compared with loops, and what the compiler does for you |
| T11 | Tiled matmul | `tl.dot` in a loop, cache use |
| T12 | Compiler knobs | `num_warps`, `num_stages` and `triton.autotune`, with measurements |
| T13 | Histogram | `tl.atomic_add` and the cost of contention |
| T14 | Softmax | Numerical care in a real ML kernel |
| T15 | Layer norm | Multi-pass kernel |
| T16 | Attention | Final puzzle: a small scaled dot-product attention |

T0 corrections:

- T06: vector add barely changes with block size, so use a kernel where it matters.
- T09: `tl.cumsum` works only within a block.
- T10, T11, T16: `tl.dot` defaults to TF32 for fp32 inputs, with an error around 2e-2. Teach `input_precision="ieee"`, a good lesson in itself.
- T12: longer time limit for autotune. Effects are real but noisy (7-39%), so show ranges.
- T13: forbid `tl.histogram` in the AST rules.

Include a short comparison panel in each lesson, "the same thing in CUDA". State only what you have measured.

## 8. Practice bank in Triton (A1, A2)

**Do not write a second test generator.** Tests, generators and oracles already exist in `reference.h` and `meta.json`, and `gen_cuda.py` generates the CUDA driver. Add a mode where the generated binary writes each test's inputs and expected outputs to a cache directory. The Triton driver loads those files, calls the user's `solve`, and compares results using the same tolerances and event protocol. This guarantees every language solves the same tests.

Read `gen_cuda.py` and `judge.py` before you design this. Heavy tests with `oracle: gpu` have no cheap expected output: use the CUDA reference solution as the oracle and record that. Tests too large to cache may be generated at run time.

**Layout:** a sibling of `cuda/` in each problem directory, `triton/{starter,solution,naive}.py`, plus an entry in `arena_engine/languages.py`, which already expects this. Meta gains:

```json
"languages": {"cuda": {"status": "full"}, "triton": {"status": "full"}}
```

**Triage of the 100 kernel problems.** Each gets one status with a one-line reason:

- `full`: the problem works in Triton as written.
- `adapted`: same task, but a different constraint or idea, with a different description note.
- `none`: the problem's point cannot be expressed in Triton. Likely examples, to be confirmed: tensor-core GEMM (92) and int8 GEMM (91), which rely on intrinsics; warp-level problems such as MoE dispatch (99). Do not fake them: the problem page shows "CUDA only" and says why.

T0 hint: Triton has no shared-memory declaration, `threadIdx` or teachable warp API. The compiler chooses shared memory itself. Atomics, `sort`, `topk`, `gather`, `histogram`, scans and reductions all work. Problems about explicit shared-memory tiling, bank conflicts or warp primitives are `none`.

**Tiers (D3).** Tiers compare against the Triton reference on this machine. Each `perf: true` problem needs a Triton naive that verify confirms is below gold, using the same rules as CUDA; otherwise `perf: false` for that language. The problem page may show the CUDA reference time for information, labelled as a different language's reference.

**Editorial.** A language tab holding its own approach and code. The shared idea stays in one place. Every statement about Triton behaviour must be measured or labelled.

**UI.** Language picker on the problem page; saved code per problem and language. Existing CUDA files stay where they are. A solved badge shows which languages are solved. Add a language filter to the list.

## 9. Engine changes (E1)

- **Puzzles.** Keep `puzzles/` as the CUDA track, so nothing moves. Add `puzzles_triton/` and `puzzles_metal/`, and a small track table that gives each one's directory, language, file extension and runner.
- **Routes.** `#/puzzles` stays CUDA. New: `#/learn/triton`, `#/learn/metal`. API paths take a track, with the old paths staying as CUDA aliases.
- **Saved files.** New languages save as `workspace/<track>/<id>.<ext>`. CUDA files and `progress.json` keys are unchanged. Test this with a copy of a realistic scratch workspace, including old-format progress.
- **Runner.** Split the CUDA specifics out of `runner.check` behind the same interface the arena's `languages.py` uses. Don't change CUDA behaviour.
- **Editor.** Syntax mode switches by language, which closes an open item from the arena plan.
- **Landing page.** Three learning tracks plus the practice bank, with a clear "start here".
- **Reporting.** Every result shows the language and the device it ran on.

**System detector.** `checker/system.py` and `GET /api/system` report, per language, `can_run` and a one-line reason:

- **CUDA:** `nvcc` and `nvidia-smi` work and a GPU is listed; `compute-sanitizer` is reported separately.
- **Triton:** the environment in `PZ_TRITON_PYTHON` loads torch, `torch.cuda.is_available()` is true, and gcc and `Python.h` are found. Default paths are under `/root/Cuda_Code/toolchains`, and the fix text names the requirements file.
- **Metal:** macOS on arm64, `xcrun` finds the Metal compiler, and a Metal device exists.

Test by actually running these probes, with short timeouts, once at server start and on a Refresh button. Never guess from the OS name alone. The landing page has a clear panel: "On this machine you can run: ... / You can't run: ... because ...", with the fix for each. Tracks that can't run stay readable: lessons, visuals and editing all work, and Run and Submit are disabled with the reason. The problem list can filter to "runnable here". The server, `pz.py` and all non-judging code must start and work on macOS and with no GPU at all, so remove any assumption that fails there, including hard-coded GPU names in the UI.

## 10. Metal (after D1)

### 10.1 Local runner (M0)

The owner copies the project to the Mac and starts it there, with no network connection between machines. `languages.py` gains a Metal entry that compiles MSL and runs it through a small Swift or Objective-C++ driver, using Xcode command line tools only, and emits the same event protocol. The rest of the app needs stdlib Python only. Installation instructions must be short and tested as far as possible from here.

Agents cannot run this code, so keep the driver small, review it carefully, and provide `pz.py doctor` output the owner can paste back when something fails.

### 10.2 Checks

Use Metal's API and shader validation as the source of Memory Error, if they prove reliable. There is no equivalent of racecheck that we know of: show "not checked" rather than a clean result. Performance tiers come from references measured on that Mac, recorded with its model name. Test data comes from the Mac's own copy of the generator, built with `clang++`. `reference.h` must therefore compile without `nvcc`; A1 checks this and reports any that do not. Tests with a GPU oracle are skipped on the Mac unless their expected output is packaged.

### 10.3 Puzzle list (first draft)

| # | Puzzle | New idea |
|---|---|---|
| M01 | Map | `kernel`, `thread_position_in_grid`, dispatching |
| M02 | Zip | Buffers and `[[buffer(n)]]` |
| M03 | Bounds | Passing sizes in; no guards are done for you |
| M04 | 2D | Grid and threadgroup sizes |
| M05 | Threadgroups | The Metal version of blocks; `threadExecutionWidth` |
| M06 | Threadgroup memory | Reverse and pooling using shared memory |
| M07 | Barriers | `threadgroup_barrier`, with the `race` visual |
| M08 | SIMD groups | `simd_sum`, `simd_shuffle`, the equivalent of warps |
| M09 | Atomics | `atomic_fetch_add_explicit`, with a histogram |
| M10 | Unified memory | Storage modes: what copies are no longer needed |
| M11 | Tiled matmul | Cache behaviour on Apple GPUs, measured |
| M12 | Softmax | A real ML kernel in MSL |

## 11. Risks

| Risk | Response |
|---|---|
| Torch import makes Triton feedback slow | Measure in T0 and show progress in the UI. Consider a persistent worker only if the delay is really bad |
| Timing noise from Python and the desktop | Time only the kernel, and use the median of repeats. Tier stability is required by the phase checks |
| Lesson rewrites are expensive for usage | V1's pilot sets the standard before any bulk work. The owner can stop after any batch |
| 100 Triton solutions cost a lot | A1's triage lets the owner stop at, for example, the 50-problem core list |
| Triton's API changes | Versions are pinned, and T0 records what exists |
| Global-memory races and small overruns are invisible in Triton | Say so in lessons and in the verdict UI; never show a clean result for what was not checked |
| Machine clock jumps cause absurd "verify took N s" warnings | Known and harmless. Do not treat them as failures |

## 12. Reporting

Each phase appends to `docs/MULTILANG_PROGRESS.md`, with real numbers and no placeholders:

- what was built, and what deviated from this plan;
- verify totals and exit codes;
- failures and open issues, stated plainly.
