# Architecture

GPU Dojo is one small Python program with no dependencies. It serves a browser app, and it judges code by
compiling and running it **in a separate child process** on your GPU. The child reports back over a simple text
protocol, so nothing the user's code does can crash the app itself.

## The big picture

```mermaid
flowchart LR
    subgraph Browser["Browser (web/)"]
        UI["Single-page app<br/>plain JS, no build step<br/>CodeMirror editor"]
    end

    subgraph App["Python app (stdlib only)"]
        CLI["pz.py<br/>command line"]
        SRV["server.py<br/>HTTP + JSON API"]
        PZ["checker/<br/>puzzle runner"]
        AR["arena_engine/<br/>arena judge"]
        SYS["checker/system.py<br/>what can this machine run?"]
    end

    subgraph GPU["Child processes on the GPU"]
        CU["CUDA binary<br/>(nvcc + harness.cuh)"]
        TR["Triton harness<br/>(separate torch/triton venv)"]
        SAN["compute-sanitizer"]
    end

    UI -- "fetch /api/..." --> SRV
    CLI --> PZ
    CLI --> AR
    SRV --> PZ
    SRV --> AR
    SRV --> SYS
    PZ --> CU
    PZ --> TR
    AR --> CU
    AR --> TR
    PZ --> SAN
    AR --> SAN

    DATA[("Content on disk<br/>puzzles/, puzzles_triton/,<br/>arena/problems/")] --> PZ
    DATA --> AR
    PZ <--> WS[("workspace/<br/>your code + progress")]
    AR <--> WS
    PZ <--> BUILD[("build/<br/>binaries, test cache,<br/>reference timings")]
    AR <--> BUILD
```

- **The browser** only displays things and sends code. All judging happens on the Python side.
- **The CLI and the web app are two front doors to the same engine.** They share the same files and progress, so
  you can switch between them.
- **Content is data, not code.** A puzzle or problem is a folder (lesson, meta.json, starter, solution, tests).
  Adding one does not touch the engine.

## Two products, one pattern

| | Puzzles | Arena |
|---|---|---|
| What you write | one kernel | a `solve(...)` function that launches your kernels |
| Who writes the tests | each puzzle's hand-written `test.cu` / `test.py` | generated from `meta.json` + `reference.h` |
| Result | a score out of 100 | a verdict (Accepted, Wrong Answer, ...) + a performance tier |
| Engine | `checker/runner.py` | `arena_engine/judge.py` |
| Languages | CUDA track, Triton track (Metal planned) | CUDA on all problems, Triton per problem |

## What happens when you press Submit

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser
    participant S as server.py
    participant J as judge.py
    participant L as languages.py
    participant C as Child process (GPU)

    B->>S: POST /api/arena/problem/{slug}/submit (code, language)
    S->>J: judge(problem, language, code)
    J->>L: static rules (e.g. "no host math" for Triton)
    alt rule broken
        L-->>J: violation
        J-->>B: Compile Error + the line
    end
    J->>L: build (nvcc, or prepare the Triton file)
    L->>C: run tests (fresh process, timeout, capped output)
    C-->>J: events: plan, test, perf, done
    J->>J: check events against the trusted test list
    opt CUDA, all tests passed
        J->>C: re-run under compute-sanitizer
    end
    J->>J: compare runtime with the reference on this GPU, pick the tier
    J-->>S: verdict, tests, tier, memory check
    S-->>B: JSON result
    S->>S: record submission + progress in workspace/
```

The key idea is **the judge does not trust the child**. The child prints structured events (the Triton harness tags them with a secret per-run
nonce). The judge only accepts tests it planned itself, recomputes each test's pass/fail from the raw checks, and
treats anything malformed as a Runtime Error.

## How one arena problem serves several languages

```mermaid
flowchart TB
    META["meta.json<br/>signature, tests, perf benches"]
    REF["reference.h<br/>the correct answer, in C++"]
    GEN["gen_cuda.py<br/>generates the test driver"]
    CACHE[("build/arena-cache/<br/>inputs + expected outputs<br/>(.bin files, test.case)")]

    META --> GEN
    REF --> GEN
    GEN -- "CUDA: compiled together<br/>with your solve()" --> CUDA["CUDA judge"]
    GEN -- "export once per problem" --> CACHE
    CACHE -- "read by" --> TRITON["Triton judge<br/>harness_arena_triton.py"]
```

- Every problem has **one source of truth**: its `meta.json` and a C++ reference.
- **CUDA** compiles your code together with a generated driver that creates the inputs and checks the outputs.
- **Triton** cannot link to C++, so the same generator **exports** the inputs and expected outputs to disk once
  (cached and validated in `build/arena-cache/`), and a Python harness feeds them to your `solve()`.
- So both languages are judged on **exactly the same data**, and adding a language never means rewriting tests.

## Performance tiers

Your time is compared with the **reference solution timed on your own GPU** (cached in `build/`), never with a
number from another machine. Ratio to the reference: ≤1.15× gold, ≤1.6× silver, ≤2.5× bronze, ≤5× slow. Each
problem also has a deliberately naive solution, and `verify` checks it lands in a worse tier than the reference.

## Safety model

This is a **learning tool, not a sandbox**. It protects you from mistakes, not from someone trying to cheat:

- User code runs in a child process with timeouts and output caps, so a hang or crash never takes the app down.
- Guard zones around output buffers catch out-of-bounds writes; CUDA also gets `compute-sanitizer`.
- Static rules stop the obvious shortcuts (e.g. using torch or cuBLAS to compute the answer).
- Known limits are documented, not hidden: code in the same process could forge results, modify inputs, or cache
  its output between benchmark runs.
- The server listens on `127.0.0.1` only and has no authentication.

## Where to find things

| Folder | What it holds |
|---|---|
| `web/` | the browser app: `app.js` (routing), `arena_*.js` (arena pages), `editor.js`, `results.js`, `viz/` |
| `server.py` | HTTP server and API routes (`/api/tracks`, `/api/arena/...`, `/api/system`, ...) |
| `pz.py` | the command line; `arena_cli.py` and `arena_api.py` are the arena's CLI and API layer |
| `checker/` | the puzzle runner, the CUDA and Triton test harnesses, Triton static rules, the system detector |
| `arena_engine/` | `spec.py` (validates problems), `judge.py` (verdicts, tiers), `languages.py` (per-language build/run/rules), `gen_cuda.py` (driver generator), `cache.py` (exported test data) |
| `puzzles/`, `puzzles_triton/` | one folder per puzzle |
| `arena/problems/` | one folder per problem: `meta.json`, `description.md`, `editorial.md`, `reference.h`, `cuda/`, `triton/` |
| `tests/` | unit tests (no GPU) and browser tests |

The editor's autocomplete (`web/editor.js`) merges document words, the generated static dictionary
`web/hints_data.js` (Triton names/docstrings from the installed triton, curated CUDA keywords/intrinsics/runtime/WMMA,
Python keywords/builtins) and per-page context names. Live checks use the standard CodeMirror lint addon and
`POST /api/lint`, implemented by `checker/live_lint.py`: Triton reuses `checker/triton_rules.py` plus a `symtable`
undefined-name pass; CUDA reuses the puzzle regex rules / `arena_engine.languages.cuda_rules` and an `nvcc -ptx`
compile check with the judge's flags and include paths. Compile results are cached under `build/live-lint/` and are
skipped while `runner.GPU_LOCK` is held, so a timing run never shares the machine with a lint compiler.
