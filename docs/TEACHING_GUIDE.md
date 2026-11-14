# Teaching guide

How to write a lesson. Short rules, one example, and how to author each visual. The checks are `python3 pz.py lint-lessons`, the cold-reader test and the accuracy check at the end. The plan behind this is section 5 and 6 of `docs/MULTILANG_PLAN.md`.

A lesson is at the new standard when its `meta.json` has `"standard": 2`. Only those lessons can fail the lint. The others are reported but ignored.

## The rules

- Teach one idea. Say it in the first two sentences.
- Show before telling. The picture or small example comes first, then the rule.
- Sentences are short, usually under 20 words. Paragraphs have at most 3 sentences.
- Define each technical term in one plain sentence, in bold, the first time it appears: `**thread**`. Use `[[thread]]` for a term that an earlier lesson already defined, and for later uses. A `[[term]]` shows its definition on hover, on focus and on tap.
- No metaphors, sales language or filler. Banned: simply, just, powerful, under the hood, the price of admission, blazing, seamless, leverage, hello world.
- Do not write "I measured", "my measurement", "this machine", "this GPU" or "when I". The app runs on other machines, so these can be false. Name the hardware from the data: "Measured on the {{times.machine.gpu}}". A single path to text (the GPU name) works in `{{ }}`. The lint rejects the phrases above.
- Every number you show comes from a measurement on this machine, stored in the lesson's `data.json`, and is written in the text as `{{path}}`. A number that is not measured is labelled as an estimate or as simulated.
- Prose is at most 600 words, not counting code and the collapsed "Going deeper". Going deeper is at most 300.
- Real code in the lesson compiles. Mark a block that must compile as ` ```cuda compile ` and run `python3 pz.py lint-lessons --compile`. Mark a Triton code block that must load as ` ```python compile `; the lint runs it in the Triton environment after `import torch, triton, triton.language as tl`. The CUDA compile check defines `TPB` (8), `TILE` (16), `MAX_CONV` (8) and `BLOCK_ROWS` (8).

## Before and after

Before (puzzle 1):

> The price of admission is that you must describe your problem as *the same small program applied to many pieces of data*.

After:

> A GPU runs the same function thousands of times at once. This function is called a **kernel**. Each copy is called a **thread**. Each thread gets its own number, and it uses that number to pick which element to work on.

The second version has no figure of speech, defines two terms, and is followed at once by a picture (`thread-grid`).

## The shape

Every lesson has these sections, in this order. The title is `# Puzzle NN: Name`.

1. `## What you will be able to do`: one sentence.
2. `## See it`: the idea in one or two sentences, then an interactive visual.
3. `## The idea`: the shortest correct explanation.
4. `## The code you need`: only the new syntax, each part explained.
5. `## Your task`: exact inputs, outputs, limits and tests.
6. `## Common mistakes`: two or three bullets, each with its symptom. Run the mistake and quote what you saw.
7. Going deeper, optional, collapsed:

```
:::details Going deeper
Optional reading.
:::
```

## Data: `data.json`

Beside `lesson.md` and `meta.json`. Write it with a script that measures, not by hand. For the pilot lessons that is `python3 learning/measure/measure.py`.

```json
{"schema": 1, "measurements": {
  "times": {"what": "...", "unit": "ms", "machine": {"gpu": "...", "date": "..."}, "method": "...", "source": "...",
            "series": [{"key": "naive", "label": "Naive", "value": 0.79, "min": 0.78, "max": 0.91}]}}}
```

In the text: `{{times.series.naive.value : 2}}` (two decimals). A path can use `key` names inside lists, and `{{a / b : 2}}` computes a ratio. The text shows the number with a tooltip. A path that does not resolve shows `[missing value: ...]` and fails the lint.

## Glossary

`learning/glossary.json`: `{"terms": {"thread": {"def": "One sentence.", "aliases": ["threads"]}}}`. A term marked `"lint": "loose"` is not checked (very common words). Add a term here before you use `[[term]]`.

A glossary term may carry its own wording for a track: `"triton": "..."` next to `"def"`. The popover shows it on `#/learn/triton/...` pages. Triton lessons use this for block, thread, grid, kernel, mask, lane and guard, whose CUDA wording would mislead.

Triton lessons (`puzzles_triton/`, data in `data.json` made by `learning/measure/measure_triton.py`) say plainly what the memory check does not cover: out-of-bounds reads, small overruns and data races. Each has a collapsed "The same thing in CUDA" panel that links to the CUDA puzzle.

**Triton puzzle rules added after the T2 batch 2 review (2026-11-12):**
- "The code you need" never prints the full answer. Show the new syntax on a different small example, or a skeleton whose key lines are numbered comments, as the CUDA lessons do (p14). A cold reader who can copy the solution has tested nothing.
- Tests compare exactly (`pz.expect_equal`) whenever the answer is exact in float32 for every summation order. Use small integer-valued inputs so sums stay below 2^24. Use `expect_close` only for real rounding (exp, division, FMA), with a tolerance that a scaled or slightly wrong answer cannot pass.
- Tests cover the edges: n = 1, 2, 3; a size that is an exact multiple of 1024 (one full block, and a full last block); one row or one column for 2D puzzles; a size bigger than any block a learner might hard-code. Test names must not assume the learner's block size.
- Where masked lanes feed a result (sums, scans, windows), add the `load_other` rule: every masked `tl.load` needs `other=`.
- The memory sentence lists what is not covered: out-of-bounds reads, small overruns inside allocator blocks, writes that skip the guard zones, and data races. Say "the memory check does not cover", not "not checked in Triton".
- Glossary terms whose CUDA wording misleads in Triton (shared memory, barrier, thread) carry a `"triton"` wording, or the lesson avoids them.

## Visuals

Write a fenced block with JSON. You never write JS. Every visual starts paused, works by keyboard (Left/Right arrows step, Space plays, Home resets), respects reduced motion (Play is off, Step works), fits 360 px, uses the theme colours, and shows its state as text too. A broken block shows a message in its place and the rest of the lesson keeps working. All of them are shown on `#/viz-demo`.

Neutral labels: in text fields you can write `{thread}`, `{block}`, `{blockSize}`, `{barrier}`, `{unit}`, `{group}`, `{globalIndex}`. They become `threadIdx.x`, `tl.program_id(0)` or `thread_position_in_grid` depending on the track.

**thread-grid.** Which thread owns which element.

````
```viz
{"type": "thread-grid", "threads": 8, "blockSize": 8, "values": [3, 8, 1, 6, 2, 9, 4, 7], "op": "x + 10",
 "highlight": "i % 2 == 0", "controls": ["blockSize", "threads"]}
```
````

`threads` is the number of elements. The launch rounds up to whole blocks, and the extra threads are hatched. `values` and `op` add an input and a result row. `highlight` marks threads where the expression is true (names: `i`, `t`, `b`, `n`, `bs`). `controls` adds sliders.

**step-kernel.** Code and values side by side; each step lights a line and outlines the cells it changes.

````
```viz
{"type": "step-kernel", "code": {"cuda": "line one\nline two"},
 "state": {"a": [1, 2], "tile": [null, null]},
 "steps": [{"line": 2, "who": "all threads", "note": "What happens.", "set": {"tile[0]": 1}, "read": ["a[0]"]}]}
```
````

`null` shows as `?`. `code` may be a string or one string per language.

**memory-path.** The levels a load passes through, with measured time per level. Needs a measurement whose `series` keys match the level keys. A scenario starts at one level and moves to the register.

````
```viz
{"type": "memory-path", "data": "latency",
 "levels": [{"key": "dram", "label": "Global memory", "note": "..."}, {"key": "reg", "label": "Register"}],
 "scenarios": [{"name": "Load from global memory", "from": "dram"}]}
```
````

**race.** Threads that share values, run in an order the reader chooses.

````
```viz
{"type": "race", "vars": {"x": null},
 "threads": [{"name": "thread 7", "steps": [{"text": "x = 8", "do": "x = 8"}, {"barrier": true}]},
             {"name": "thread 0", "steps": [{"barrier": true}, {"text": "got = x", "do": "got = x"}]}],
 "orders": [{"name": "reader first", "order": [1, 1, 0, 0]}],
 "check": {"expr": "got == 8", "good": "...", "bad": "..."}}
```
````

`do` is `name = expression`. A barrier step makes a thread wait for the others. When any step has a barrier, a checkbox removes the barriers.

**tile-walk.** Hits and misses of a naive and a tiled matrix multiply in a cache. The counts are simulated and the block says so. The model is `learning/measure/cache_model.py`; the browser test compares the page with it.

````
```viz
{"type": "tile-walk", "n": 8, "tile": 4, "line": 4, "cacheLines": [2, 4, 8, 16, 32], "defaultLines": 4}
```
````

**chart-measured.** Bars from a measurement in `data.json`. The caption says what was measured, on which GPU, when, and how.

````
```viz
{"type": "chart-measured", "data": "times", "series": ["naive", "tiled"], "relativeTo": "tiled"}
```
````

**grid-2d and thread-grid titles.** A visual with sliders must not state a size in its title, because the size changes. Write a placeholder instead and the page fills it in live: `{rows}`, `{cols}`, `{blockX}`, `{blockY}`, `{blocksX}`, `{blocksY}` and `{elements}` for `grid-2d`; `{elements}`, `{blockSize}`, `{blocks}` and `{threads}` for `thread-grid`; `{valid}` for `warp-lanes`. The lint rejects a title with digits or number words when the block has `controls`, and the browser test checks the title after every slider move.

**scan-tree.** How a reduction or a prefix sum combines values in rounds. Each step adds one row under the earlier rows. The page computes every value from the algorithm and says "Simulated"; the browser test compares every row with an independent calculation in Python.

````
```viz
{"type": "scan-tree", "mode": "reduce", "a": [3, 1, 4, 1, 5], "b": [2, 7, 1, 8, 2], "slots": 8}
{"type": "scan-tree", "mode": "reduce", "values": [3, 1, 4, 1, 5, 9, 2, 6, 5, 3], "threads": 4}
{"type": "scan-tree", "mode": "scan", "values": [3, 1, 4, 1, 5, 9, 2, 6]}
{"type": "scan-tree", "mode": "blocks", "values": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], "chunk": 4}
```
````

`reduce`: `values` (or `a` and `b`, which the page multiplies) are added with a tree. `slots` is a power of two up to 16, and slots without data hold 0. With `threads` the page first runs a block-stride loop (thread t adds columns t, t + threads, ...) and then the tree over the threads. `scan`: Hillis-Steele; every round has a read step and a write step. `blocks`: scan each chunk, take the chunk totals, scan the totals, add each total to the chunks after it.

**warp-lanes.** The 32 lanes of one warp adding their values with `v += __shfl_down_sync(mask, v, offset)`. Click a lane to follow it. The page computes the values from the rules of the shuffle and says "Simulated". The test compares it with an independent calculation and, for the default input, with the 32 values read back from the GPU (`lanes` in `puzzles/p17_warp_sum/data.json`).

````
```viz
{"type": "warp-lanes", "title": "A warp adds its lanes ({valid} have data)", "values": [32 whole numbers], "valid": 32, "controls": ["valid", "shuffle", "order", "variant"]}
```
````

`controls` picks which choices appear: `valid` (how many lanes have data), `shuffle` (`down` or `xor`), `order` of the offsets (16 to 1 or 1 to 16) and `variant` (`zero`: lanes without data load 0 and stay; `early`: they return early, and the page shows values that CUDA does not define as `?`).

**warp-compact.** Two warps keep the numbers that are greater than 0 and pack them into one output array: ballot mask, popcount rank, and an atomic counter. The page computes every mask, rank, base and slot and says "Simulated"; the browser test compares them with an independent calculation for all four combinations of the choices.

````
```viz
{"type": "warp-compact", "title": "Warps keep their positive numbers and pack them", "values": [64 whole numbers], "controls": ["level", "first"]}
```
````

`values` are the numbers of warp 0 (the first 32) and warp 1. `level` is `warp` (one atomic per warp) or `block` (one atomic for the block, warp offsets from the counts). `first` (0 or 1) is the warp that reaches the counter first, for `level` `warp`. `controls` picks which choices appear.

**memory-access.** The addresses that the 32 lanes of one warp use for each memory instruction of a matrix transpose, with the number of 32-byte sectors (global memory) or passes (shared memory banks). Address arithmetic, nothing timed: the browser test recomputes every address, and compares the sector and pass counts with the Nsight Compute counters in `puzzles/p20_transpose/data.json`.

````
```viz
{"type": "memory-access", "title": "The memory accesses of a warp in a transpose", "n": 4096, "kernel": "naive", "controls": ["kernel"]}
```
````

`kernel` is `naive`, `tiled` (tile[32][32]) or `padded` (tile[32][33]). Step shows one instruction at a time.

**softmax-numerics.** Softmax of a short row plus a shift s, in 32-bit float, without and with subtracting the maximum. The page rounds with `Math.fround` after every operation and says "Simulated". `data` names a measurement with `rows` (`shift`, `exp`, `plain`, `stable`, ...) that was read back from the GPU; when the slider is on a measured shift the GPU values are shown, and the browser test compares them with the page and with an independent float32 calculation. Step visits the measured shifts.

````
```viz
{"type": "softmax-numerics", "title": "Softmax of 1, 2, 3 plus a shift s, in 32-bit float", "row": [1, 2, 3], "min": -200, "max": 200, "data": "numerics"}
```
````

**fragment-layout.** Which of the 32 lanes holds each element of a 16 x 16 wmma fragment, for matrix_a, matrix_b and the accumulator, as read back from the GPU (`data` names a measurement with `a`, `b`, `acc`: for each lane the numbers 16 r + c of the elements it holds). The caption says the layout is not part of the CUDA specification. Step moves to the next lane.

````
```viz
{"type": "fragment-layout", "title": "Which lane holds which element of a fragment", "data": "layout", "matrix": "acc", "controls": ["matrix"]}
```
````

The older `diagram` and `explorer` blocks still work.

## Checks

0. **Quoted messages:** an error or sanitizer message quoted in a lesson must have been produced by running the mistake through `python3 pz.py check --file`. `learning/measure/measure_v2b.py` does this for batch 2 and stores every message in `data.json` under `checks`; `tests/test_lint.py` fails when a quoted message is not there.
1. **Lint:** `python3 pz.py lint-lessons [--track t] [--compile] [id ...]`. Word limit, banned words, long sentences (warning), required sections, one visual at least, valid visual JSON and data keys, glossary terms, typed performance numbers, two or three common mistakes.
2. **Cold-reader test:** a fresh agent with no other context reads only `lesson.md` and the visuals, then attempts the puzzle. It reports each place it got confused. A failed attempt is a lesson bug.
3. **Accuracy:** the code in the lesson compiles, and every claim about behaviour was run. Say how in the commit or progress note.
4. **Browser test:** `python3 tests/browser_lessons.py` (1280 and 360 px, both themes, steps every visual, no JavaScript errors, no sideways scroll, reduced motion).
