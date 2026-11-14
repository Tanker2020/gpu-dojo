You are writing the physics core of a particle effects engine: millions of independent particles (sparks, dust, rain) pushed around by gravity, air drag and a spring that pulls them back to the origin. The game loop calls `sim_step` many times per second with a few sub-steps each; once in a while the renderer asks for the positions to draw them. The state is big (24 bytes per particle, 100 MB for four million) and PCIe is slow compared with the GPU's memory, so the state must **stay on the device** between calls: it goes up once, the positions come down only when somebody asks, and velocities never come down at all.

Each particle `i` has a position and a velocity, stored interleaved as `x, y, z` (3 floats per particle). One **sub-step** of length `dt` updates every particle independently, for each axis `a` in `x, y, z`:
```
acc  = g[a] - spring * p[a] - drag * v[a]
v[a] = v[a] + acc * dt          // velocity first ...
p[a] = p[a] + v[a] * dt         // ... then the position, with the NEW velocity (semi-implicit Euler)
```
Particles never interact with each other. All arithmetic is `float`.

## API
```cpp
struct Sim;                                         // you define it: the device state and whatever else you need

// n >= 0 particles; g = (gx, gy, gz), drag and spring are constants of this simulation. Until sim_set_state is called all
// positions and velocities are 0 (at rest at the origin).
Sim* sim_create(int n, float gx, float gy, float gz, float drag, float spring);

// Replaces ALL positions and velocities. h_pos and h_vel: HOST pointers (pageable memory), n * 3 floats each, valid only during the call.
void sim_set_state(Sim* s, const float* h_pos, const float* h_vel);

// Advances every particle by `steps` sub-steps of length dt (steps >= 0; steps = 0 does nothing).
void sim_step(Sim* s, float dt, int steps);

// Copies the current positions (n * 3 floats) into h_pos (HOST pointer, pageable). Synchronous: complete when the call returns.
// It does not change the simulation: calling it twice in a row returns the same numbers.
void sim_get_positions(Sim* s, float* h_pos);

void sim_destroy(Sim* s);
```
All functions have C++ linkage and are called from one host thread. Several simulations can exist at the same time, with different sizes and constants.

## Requirements
### Functional
- After any sequence of calls, `sim_get_positions` returns the positions of the reference simulation (semi-implicit Euler exactly as above) within `|got - expected| <= 1e-3 + 1e-4 * |expected|`. The tolerance absorbs floating-point differences between the CPU and the GPU (fused multiply-add, evaluation order); explicit Euler or a missing sub-step is far outside it.
- `sim_set_state` can be called again at any time and replaces the state completely; `sim_step` with `steps = 0` and repeated `sim_get_positions` calls change nothing.

### Non-functional
- Judge-enforced budget (see the resources card), with `up` = 24 bytes × n per `sim_set_state` call and `down` = 12 bytes × n per `sim_get_positions` call:
  - host→device traffic at most `up` plus 4 KB: **the state is uploaded only by `sim_set_state`**,
  - device→host traffic at most `down` plus 4 KB: **only positions, only when requested**,
  - peak device memory at most `56 × n + 1 MB` (summed over live simulations): room for the state plus one spare copy, not more,
  - at most 6 device allocations per simulation, at most `4 × calls + 16` memcpy calls,
  - no device memory left allocated after `sim_destroy`.
- Only CUDA runtime + device code; no external libraries. The counters work by intercepting the CUDA runtime memory API (an honor system for learning, not a contest).
- Performance is measured on one sequence with 4,194,317 particles: one `sim_set_state`, then eight rounds of `sim_step(dt = 1/64, steps = 100)` followed by `sim_get_positions`, including `sim_create` and `sim_destroy`.

## Example
```
sim_create(n = 2, g = (0, -8, 0), drag = 0.5, spring = 0)
sim_set_state(pos = [0,10,0,  1,0,-1], vel = [1,0,0,  0,2,0])
sim_step(dt = 0.25, steps = 2)
sim_get_positions()   -> [0.410156, 8.5625, 0,   1, -0.617188, -1]
        (particle 0, x: acc = -0.5 -> v = 0.875 -> p = 0.21875; acc = -0.4375 -> v = 0.765625 -> p = 0.410156)

sim_create(n = 1, g = (0, 0, 0), drag = 0, spring = 1)
sim_get_positions()   -> [0, 0, 0]                    (before any set_state: at rest at the origin)
sim_step(dt = 0.5, steps = 3)
sim_get_positions()   -> [0, 0, 0]                    (no force acts on a particle at rest at the origin)
sim_set_state(pos = [2,0,0], vel = [0,0,0])
sim_step(dt = 0.5, steps = 1)                         (acc = -2 -> v = -1 -> p = 1.5)
sim_get_positions()   -> [1.5, 0, 0]
sim_get_positions()   -> [1.5, 0, 0]
```

## Constraints
- 0 ≤ n ≤ 16,777,216
- 0 ≤ steps ≤ 10,000
- |position|, |velocity| ≤ 100 at set_state; 0 < dt ≤ 0.125, 0 ≤ drag ≤ 2, 0 ≤ spring ≤ 4 (the simulation stays stable)
