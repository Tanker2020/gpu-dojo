## Overview
Sliding-window attention keeps the causal rule (token `i` never sees the future) and adds a second one: token `i` only sees the **last `W` tokens**, itself included, so the allowed region of the score matrix is a **band** along the diagonal. Models such as Mistral and Longformer use it because the cost per token no longer grows with the sequence length: `O(S·W·d)` instead of `O(S²·d)`. That is the whole point of the problem: if you compute a full `S × S` score matrix and mask it, you have thrown away the benefit.

What is new compared with [causal attention](#/arena/causal-attention):
- **Both ends of the window can be off by one.** The window has exactly `W` keys: `i − W + 1 ≤ j ≤ i`. `W = 1` means "only myself" (so `output = V`), and `W ≥ S` is plain causal attention.
- **Work must be proportional to `W`**, so a block has to start its key loop at the *left* edge of its window, not at key 0. With `W = 512` and `S = 16,384` that is 32 times less work than the full triangle's average.
- **A tile can be completely outside some rows' windows.** The first tile visited by a block of 32 query rows is chosen for the first row; for the 32nd row it can lie entirely to the left of the window. In the online softmax that row then has a running maximum of `−∞` after the tile, and the update `exp(m_old − m_new)` becomes `exp(−∞ − (−∞)) = NaN` unless you handle "nothing seen yet" explicitly. In plain causal attention this cannot happen, because key 0 is always visible.

It builds on the stable softmax of [Puzzle 22](#/puzzles/p22_softmax), and the online-softmax loop is explained in [softmax attention](#/arena/softmax-attention).

## Approach 1: Masked full attention, head by head
### Intuition
Compute the whole `S × S` scores of a head, softmax each row over its window (everything else gets weight 0), multiply with `V`. Correct for every `W`, and the simplest code, but it pays for `S²` scores per head however small the window is.

### Implementation
```include cuda/naive.cu
```

### Complexity
- FLOPs `4·H·S²·d`, no matter how small `W` is; scratch `S²` floats (1 GB at `S = 16,384`), written and read three times for each of the `H` heads.
- At `S = 16,384, W = 512` only 3% of the score matrix is inside the window.

## Approach 2: Fused band attention that skips the tiles outside the band
### Intuition
Use the fused online-softmax kernel with these changes:
- A block of 32 query rows `q0..q0+31` needs the keys `max(0, q0 − W + 1) .. q0 + 31`: the union of its rows' windows. The start is rounded down to a tile (16 keys), so each row scores at most `W + 31 + 15` keys, of which `W` are inside its own window.
- The tiles at the two edges of that range carry the exact per-row mask `qi − W + 1 ≤ j ≤ qi`.
- The "nothing seen yet" case: while a row's running maximum is still `−∞`, the correction factor is 1 and the probabilities are 0, instead of `exp(−∞ − (−∞))`.
- The grid is `(query blocks, H)`: one launch for all heads. `W` is a runtime value and can exceed `S`, so computing the start in 64-bit (`q0 − W + 1` with `W` up to 10⁶) keeps it safe.

### Implementation
```include cuda/solution.cu
```

### Complexity
- FLOPs about `4·H·S·(W + 46)·d`; no scratch, and traffic is the inputs, the output and the re-reads of the band of `K`, `V` per block (from L2).
- `alt_no_left_skip.cu` in the Solutions tab is the same fused kernel that always starts at key 0 and masks: still correct, still no `S × S` memory, but `O(S²)` work.

## Performance on your GPU
```perf-table
```
With `(H, S, d, W) = (8, 16384, 64, 512)` the band kernel takes **5.82 ms** (2.9 TFLOP/s on the 16.9 GFLOP that lie inside the band), the same kernel without the left skip 89.6 ms (15× slower: it scores the whole triangle), the masked three-kernel version **610 ms** (105× slower). For `(8, 8192, 128, 128)`: 1.78 ms, 46.2 ms (26×), 282 ms (159×). The speed-up is much larger than the ratio of "useful" work in the first case because the band version also avoids the scratch matrix traffic: profiling the three-kernel version, its score kernel needs 53 ms and the weighted sum 12 ms per head, regardless of the window. The band kernel reaches only about 2.9 TFLOP/s: it uses 32-row tiles and the same two-scores-per-thread mapping as the other fused kernels in this family; a register-tiled kernel like the one in [flash attention](#/arena/flash-attention) would run the same band several times faster.

## Common mistakes
- **Window one too short** (`j > i − W + 1`, i.e. `W − 1` keys) or **one too long** (`j ≥ i − W`): *Wrong Answer*, already on Example 1 (the equal-score example turns the window size into the divisor of the average).
- **Excluding the current token** (`j < i`): the first row sees nothing and the result is `nan` (*Wrong Answer*). **Ignoring the window** and doing causal attention: *Wrong Answer* whenever `W < S`; the "keys shrink with position" test makes the first key outside the window the largest score so even a window one too long is loud.
- **Starting the key loop with `⌈(q0 − W + 1)/16⌉` instead of rounding down**: the first tile of the range is skipped and the oldest keys of the first rows are lost (*Wrong Answer*, `S = 130, W = 70`).
- **No "nothing seen yet" guard**: a `nan` appears in every row whose window starts after the first visited tile (*Wrong Answer*, caught by the `W = 1` test). In causal attention the same omission would pass.
- **Wrong head stride** (`S − 1` instead of `S` rows per head): *Wrong Answer*, from Example 2 (two heads) on.
- **No max subtraction** (`nan`) and **no `1/√d`**: *Wrong Answer*. **Window larger than `S` overflowing an `int`** (`i − W + 1` with a huge `W`): use 64-bit arithmetic or clamp `W` first.

## Going further
Mistral 7B uses a 4096-token window and a rolling KV cache of exactly `W` entries, so memory stops growing with the sequence; because information still propagates through the layers, the effective receptive field is `layers × W`. Longformer and BigBird add global tokens on top of the band. FlashAttention-2's sliding-window mode uses the same tile-skipping bounds as here.
