## Overview
A selective scan is, for every (batch, channel, state) triple, a **first-order linear recurrence** `h_t = a_t · h_{t-1} + b_t` along the sequence, with `a_t = exp(delta_t · A)` and `b_t = delta_t · B_t · u_t` (both depend on the input at step `t`, which is what "selective" means), followed by a read-out that sums the states of a channel with weights `C_t`. The same recurrence is the subject of [Linear Recurrence](#/arena/linear-recurrence), and the reason it can be parallel along the sequence is the one behind [Prefix Sum](#/arena/prefix-sum): composing two steps `h → a₂(a₁h + b₁) + b₂` gives another step of the same form, so the operation is associative.

The cost is memory: `u`, `delta` and `y` have `batch · seq · dim` elements each (up to 70 million here), the work per element is 16 states of `exp`, a few multiply-adds and the read-out, and the arithmetic intensity stays low, so the target is DRAM bandwidth. What decides the design is **how many independent pieces of work exist**: `batch · dim` channels can run in parallel for free, but a single long sequence (batch 1, 256 channels, 262,144 steps) gives only 256 of them, far too few for a GPU. For that case the sequence has to be cut into chunks, which needs the associative form of the recurrence.

## Approach 1: one thread per (batch, channel), serial over the sequence (naive)
### Intuition
Every thread owns one channel of one sequence, keeps its `nstate` states in a local array and walks all `seq` steps. It is the literal reading of the definition, and for many channels it works. The channel index is the fastest index of `u`, `delta` and `y`, so the loads and stores of a warp are coalesced; `Bm` and `Cm` are the same for all threads of a block.

### Implementation
```include cuda/naive.cu
```

### Complexity
`batch · seq · dim · nstate` exponentials and multiply-adds, but only `batch · dim` threads, each running `seq` dependent steps. With 8 × 2,048 = 16,384 channels the GPU is reasonably (not fully) filled and the loop is latency bound; with 256 channels and 262,144 steps, 256 threads run for hundreds of milliseconds while the other 99% of the GPU idles. The local array indexed by the loop variable also lives in local memory (cache), not in registers.

## Approach 2: stage tiles in shared memory, states in registers, still serial over the sequence
### Intuition
Keep the same parallelism but remove the per-step latency: a block of 128 channels loads 16 time steps of `u`, `delta` (coalesced across channels) and of `Bm`, `Cm` (shared by all channels) into shared memory with all the loads in flight together, then each thread runs the 16 steps with its `nstate` states in registers (the kernel is a template on the state count, rounded up to 1, 2, 4, 8, 16, 32 or 64, with the extra states masked to zero). `exp(x)` becomes `exp2f(x · log2 e)` with `A · log2 e` precomputed, a single hardware instruction.

### Implementation
```include cuda/alt_no_split.cu
```

### Complexity
Same asymptotics as Approach 1 but with the latency hidden: when there are enough channels it is as good as it gets. It still has `batch · dim / 128` blocks, so the long single sequence remains a disaster.

## Approach 3: split the sequence into chunks (the solution)
### Intuition
Over a chunk of consecutive steps the recurrence composes into one affine map `h → P · h + L`. `P` is a product of exponentials, i.e. `exp(A · Σ delta)` over the chunk, and `L` is the state the chunk ends in when it starts from 0. Three kernels:
1. **chunk summaries**: for each (batch, chunk, channel) run the chunk from 0 and store `L` (all states) and `Σ delta`; all chunks are independent;
2. **carry**: for each (batch, channel, state), walk the `C` chunks in order: `start[c+1] = P_c · start[c] + L_c` (a few hundred steps at most, and thousands of independent threads);
3. **outputs**: rerun every chunk from its true start state and write `y`.

Splitting costs a second read of `u` and `delta` (5 array passes instead of 3), so the solution only splits when `batch · ceil(dim/128) < 128` blocks, and then into enough chunks for about 560 blocks. The state across chunk boundaries is the only information that moves between kernels.

### Implementation
```include cuda/solution.cu
```

### Complexity
The same work as before plus the summaries (a second pass over `u`, `delta` and `Bm`, no output) and the carry (negligible). Memory traffic: 3 arrays (12 bytes per element) for the unsplit case, 5 arrays (20 bytes) when split.

## Performance on your GPU
```perf-table
```
Measured on the RTX 4070 Ti SUPER: the solution takes 0.84 ms at (8, 2,048, 2,048, 16) (400 MB moved: 480 GB/s, 71% of the 672 GB/s peak) and 2.85 ms and 2.71 ms for the two split cases, which move 1.34 GB each (about 470 GB/s). So all three benchmarks run at roughly the same fraction of the DRAM bandwidth: the split costs exactly the extra traffic. The naive kernel needs 3.0 ms on the first shape (3.8x), 352 ms on the long single sequence (122x) and 43 ms on (2, 32,768, 1,024, 16) (16x). The shared-memory kernel without splitting is as fast as the solution on the first shape (0.81 ms) and 24x and 3.2x slower on the other two (69.6 ms and 8.8 ms): its staging is not the problem, the missing parallelism is. These runs read each array once from DRAM; the arrays are 134 to 268 MB each, well above the 48 MB L2.

## Common mistakes
- **No carry between chunks** (rerunning every chunk from zero): the first test that is split (a sequence of 70 steps already splits into two chunks of 64) gives Wrong Answer, 4 of 19 tests pass.
- **A wrong carry**: forgetting the decay `P` when adding a chunk's contribution to the next chunk (`state + L` instead of `P · state + L`) or using only the last step's `delta` in the sum: Wrong Answer on the slow-decay test, which has a state that remembers hundreds of steps (7 of 19 pass). With fast decay `P ≈ 0` and these bugs would stay invisible; the slow-decay and `A = 0` tests exist for that reason. Storing the state *after* a chunk as the start state of the same chunk: Wrong Answer (4 of 19 pass).
- **Layout mix-ups**: reading `A` as `(state, dim)` instead of `(dim, state)`, swapping `Bm` and `Cm`, forgetting `delta` in the input term, using `exp(+delta·A)`, or forgetting the `Dskip · u` term: Wrong Answer on the first example or the second one (the examples use batch 1 or 2, dim 1 or 2 and state 1 or 3 so that none of these coincide).
- **Tile and chunk boundaries**: not clamping the end of a chunk or the last 16-step tile to `seq`: Wrong Answer from the first test whose length is not a multiple of the tile (or an out-of-bounds read).
- **Padding channels**: the last block of channels has threads past `dim`. Loading `u` without the `d < dim` guard is correct in the outputs (the extra values are never used) but reads past the array: Memory Error with all 19 outputs right. Storing `y` without the guard writes past the end: Wrong Answer.
- **Wrong state count dispatch**: using a kernel for 8 states when `nstate` is 9 to 16 drops states: Wrong Answer on `nstate = 16`.
- **A missing `__syncthreads()` before reloading the shared tile**: not reproducible. In one run `racecheck` reported it (Race Detected, all outputs right), in another run of the same file the outputs were wrong (Wrong Answer, 11 of 19 pass). Whichever comes first depends on timing.
- **Not a bug although it looks like one**: staging `y` through shared memory "to make the stores coalesced" is unnecessary when consecutive threads handle consecutive channels (their stores are already contiguous), so the barrier before such a store is not needed either: removing it was Accepted in my experiment (that is how I found out the staging was pointless, and the solution stores directly).

## Going further
- **One-pass scans**: the split version reads `u` and `delta` twice. A decoupled look-back scan (as in CUB's prefix sum, see [Prefix Sum](#/arena/prefix-sum)) lets each chunk publish its summary and wait only for its predecessor, which brings the traffic back to 12 bytes per element for any shape; the real Mamba kernels do this with a warp-level associative scan inside a chunk.
- **Using the associative form inside a chunk** as well: a thread block can scan 128 time steps in parallel with the `(a, b)` operator, so that a single channel is processed by many threads. Here each channel is handled serially inside a chunk, which is enough because the chunks supply the parallelism.
- **Training needs the backward pass**, which is the same kind of recurrence run in reverse over the sequence (and recomputes the states rather than storing them, as in [Attention Backward](#/arena/attention-backward)).
- **Related problems**: [Causal Depthwise Conv1d](#/arena/causal-depthwise-conv1d), the other sequence mixer in a Mamba block; [Segmented Prefix Sum](#/arena/segmented-prefix-sum).
