## Overview
The structure of this design is "data resident on the device, small API calls on top of it". Two ideas make it fast. **Residency**: the 24-byte-per-particle state goes up once in `sim_set_state` and positions come down only on request (and only the positions: 12 of the 24 bytes). **Fusing the time loop**: because particles do not interact, the `steps` sub-steps of one `sim_step` call are independent per particle, so one thread can run *all* of them while its particle sits in registers. One kernel launch, one read and one write of the state, instead of `steps` of each.

## Clarifying the requirements
- *Access pattern:* a long simulation: many `sim_step` calls with several sub-steps, an occasional `sim_get_positions`, rarely a `sim_set_state`. Per sub-step each particle does about 18 flops on 24 bytes of state.
- *What dominates cost?* Measured on this machine (RTX 4070 Ti SUPER, GDDR6X 672 GB/s peak, PCIe pageable 17.9 GB/s up / 17.3 GB/s down). For 4.2 million particles the state is 100 MB. **One pass over it** (read 100 MB, write 100 MB) takes about **0.38 ms** at the measured ~530 GB/s, so a naive `sim_step(steps = 100)` costs 38 ms. The transfers: 100 MB up takes 6 ms, and **50 MB of positions down takes 3.0 ms**, per read. The arithmetic of 100 sub-steps (4.2 M × 100 × 18 flops = 7.6 GFLOP) is about 0.3 ms on the GPU's FP32 units.
- *Which limits bind?* `h2d` is at most the state uploaded in `set_state` calls (no re-upload per step, which would cost 6 ms per call), `d2h` at most 12 bytes per particle per `get_positions` (not the velocities as well), `device_bytes_peak` at most 56 bytes per particle (the state, with room for a spare copy), a handful of allocations, nothing left behind.
- *Semantics:* the state is zero until set; `steps = 0` and repeated reads change nothing; several simulations coexist (no global buffers).

## Design 1: resident state, one kernel per sub-step
```include cuda/naive.cu
```
The state is uploaded once and only positions come down, so it satisfies every transfer limit. But `sim_step(dt, steps)` is a host-side loop of `steps` launches, and each launch reads and writes the whole state (24 bytes per particle each way): `steps` passes over 100 MB. On the benchmark the 800 launches take 302 ms of GPU time (0.38 ms each, bandwidth-bound at ~530 GB/s).

## Design 2: resident state, all sub-steps inside one kernel
```include cuda/solution.cu
```
- `step_fused` loads the particle's 6 floats into registers, runs `steps` sub-steps in a loop, and stores 6 floats. Memory traffic is independent of `steps`; the kernel becomes compute-bound (it takes 0.33 ms for 100 sub-steps, about the cost of **one** pass of Design 1).
- A grid-stride loop makes the launch independent of `n` (the grid is `ceil(n / 256)` blocks; the loop also handles any smaller grid) and a guard handles `n` that is not a multiple of the block size.
- `sim_step` is asynchronous: the launch returns immediately, and the host only waits in `sim_get_positions`, where the copy runs in stream order after the kernel. (Repeated `sim_step` calls queue up, which also hides the launch cost.)
- State is zeroed in `sim_create`, so reading before the first `set_state` is well defined.
- There is no double buffer: each thread reads and writes only its own particle, so the update can be done in place. (A design with a second state copy for ping-pong buffers is also within the memory limit but pays for it with a parity bug waiting to happen.)

## Resource & performance analysis
```perf-table
```
Measured end to end: Design 2 takes about **35 ms** for the whole sequence (one 100 MB upload, eight rounds of 100 steps, eight 50 MB downloads), Design 1 about **332 ms** (9.4x slower). The profile of Design 2: kernels 2.6 ms in total (8 x 0.33 ms), uploads 6.2 ms, downloads 24.0 ms (8 x 3.0 ms), the rest is allocation and the driver. So Design 2 is **transfer-bound**: 30 ms of the 35 are PCIe, and further kernel tuning would not help; the only remaining lever is to ask for positions less often (or use pinned memory for 24 GB/s: 50 MB in 2.1 ms). The resources card for both designs reads 100.7 MB up (exactly the state), 402.7 MB down (8 x 50.3 MB of positions), 2 allocations, 100.7 MB device memory.

## Trade-offs and alternatives
- **Fusing works because the particles are independent.** With interactions (collisions, N-body forces, a neighbour grid) each sub-step needs the other particles' new positions, so the time loop must stay outside the kernel (or use a cooperative grid-wide barrier) and the work per sub-step becomes the cost to optimize.
- **CUDA Graphs** would cut the launch overhead of a Design-1-style loop (800 launches at ~1.4 us each is only 1 ms here, the cost is bandwidth, not launching); they pay when each sub-step has several small kernels.
- **Structure-of-arrays vs interleaved xyz.** The interleaved layout is dictated by the API (it is what the host gives us and wants back). Inside the device you may store x, y, z in separate arrays so that a warp's loads coalesce perfectly, but then `set_state` and `get_positions` need a transpose kernel (cheap compared with the PCIe time).
- **Precision tradeoffs:** `float` state with 100 sub-steps accumulates errors of order 1e-6 relative; that is why the tolerance is 1e-4.
- **Asynchronous readback:** a renderer would use double-buffered pinned staging and an event, so the copy of frame N overlaps the simulation of frame N+1; the synchronous API of this problem hides that.

## Common mistakes
- Explicit Euler (updating the position with the old velocity): **Wrong Answer** (`x = 0.46875, expected 0.410156`).
- Ignoring `steps` in the fused kernel, or off-by-one in the loop: **Wrong Answer**.
- Capping the grid (`min(blocks, 1024)`) without a grid-stride loop: **Wrong Answer** on `n = 1,000,003` (`particle 262189`).
- No guard `i < n` for `n` that is not a multiple of the block size: **Wrong Answer**, or **Memory Error**.
- Downloading the velocities as well, or uploading the state again before every step: **Resource Limit Exceeded** (`d2h_bytes` / `h2d_bytes`).
- Forgetting `cudaFree` for the velocity buffer: **Memory Leak**.
- Static (global) device buffers shared by all simulations: **Wrong Answer** or **Runtime Error** in the two-simulations test.

## Going further
Particle systems in game engines (Unity VFX Graph, Unreal Niagara GPU emitters) keep particle state in GPU buffers and only render from them; CUDA's own samples (`nbody`, `particles`) show the interacting versions. For the next level, look at how sub-stepping with a fixed time step and interpolation decouples the simulation rate from the frame rate.
