## Overview
Each element's chain of `rounds` hashes is completely independent, and the loop-carried state (a single 32-bit value) fits in a register. The whole difference between a fast and a hopeless solution is *where the loop lives*: inside the kernel (one load, `rounds` rounds in registers, one store) or outside it (one kernel launch per round, the whole array through DRAM every time). See [Puzzle 6](#/puzzles/p06_blocks) for the mapping.

## Approach 1: One kernel launch per round
### Intuition
Launch a kernel that applies one round and run it `rounds` times, ping-ponging through `out`. It is easy to get right, but every round streams the whole array: 8 bytes of DRAM traffic for about 12 integer operations.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Traffic: `8 * N * rounds` bytes plus `rounds` launches. For `N = 25M`, `rounds = 64` that is 12.8 GB, so about 19 ms even at full DRAM speed: it is a memory-bound loop of 64 passes.

## Approach 2: Loop inside the kernel
### Intuition
One thread owns one element: it loads the value once, applies the 4-byte FNV-1a round `rounds` times with the loop in registers (the compiler unrolls the four byte steps), and stores once. The kernel becomes *compute-bound* on 32-bit integer multiplies, which is the right regime for a hash chain.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Traffic: `8 * N` bytes, independent of `rounds`. Work: `rounds * N * ~12` integer operations (4 xor, 4 multiplies, shifts and masks).
- Arithmetic intensity grows linearly with `rounds`; at 64 rounds about 96 operations per byte.

## Performance on your GPU
```perf-table
```
N = 25,000,000, `rounds` = 64. Measured: the in-register kernel takes 1.139 ms (about 16862 G nominal integer operations per second, counting 12 per round) and the launch-per-round version 22.203 ms, 19.5x slower. The naive version never gets compute-bound: it is stuck at DRAM bandwidth.

## Common mistakes
- **Hashing bytes high-first** (big-endian) or xoring after the multiply (FNV-1 instead of FNV-1a): a different hash. *Wrong Answer* on every random input.
- **Not restarting from the offset basis each round** (carrying `h` into the next round): *Wrong Answer* from round 2.
- **Off-by-one in the round count** (`<=` or starting at 1): *Wrong Answer* (also caught by the `rounds = 0` identity test).
- **Launching `rounds` kernels**: correct but the tier is *very slow*.
- **Signed arithmetic** (`int h`): signed overflow is undefined behaviour in C++; use `unsigned int`.

## Going further
Hash chains are the core of rainbow-table password cracking and of proof-of-work mining, where GPUs excel because every chain is independent. Real implementations pack more work per thread to hide the integer-multiply latency (instruction-level parallelism: several chains per thread) and use the funnel-shift and `lop3` instructions the compiler emits for mixing.
