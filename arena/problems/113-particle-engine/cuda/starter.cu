#include <cuda_runtime.h>
#include <cstddef>

// A particle engine: n independent particles (they never interact), advanced in time by a physics step.
// All arrays are HOST pointers, interleaved x, y, z (3 floats per particle).
//
//   sim_create(n, gx, gy, gz, drag, spring)   n >= 0 particles, all at rest at the origin until sim_set_state is called.
//   sim_set_state(s, pos, vel)                replace ALL positions and velocities (n * 3 floats each).
//   sim_step(s, dt, steps)                    advance every particle by `steps` sub-steps of length dt. One sub-step, per axis a:
//                                                 acc = g[a] - spring * p[a] - drag * v[a];   v[a] += acc * dt;   p[a] += v[a] * dt;
//   sim_get_positions(s, pos)                 copy the current positions (n * 3 floats) to the host. Synchronous.
//   sim_destroy(s)
//
// Budget: the state stays on the device between calls. State goes up only in sim_set_state, only positions come down, and
// only in sim_get_positions.
struct Sim {
    // TODO
};

Sim* sim_create(int n, float gx, float gy, float gz, float drag, float spring) {
    // TODO
    return new Sim;
}

void sim_set_state(Sim* s, const float* h_pos, const float* h_vel) {
    // TODO
}

void sim_step(Sim* s, float dt, int steps) {
    // TODO
}

void sim_get_positions(Sim* s, float* h_pos) {
    // TODO
}

void sim_destroy(Sim* s) {
    delete s;
}
