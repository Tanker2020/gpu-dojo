#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

// Design 1: also resident (state uploaded once, positions downloaded on request), but the time loop is on the HOST: one
// kernel launch per sub-step, and every launch streams all 24 bytes per particle through DRAM (read) and back (write).
// Correct, within every transfer limit, and bandwidth-bound: `steps` full passes over the state instead of one.
struct Sim {
    int n;
    float gx, gy, gz, drag, spring;
    float* d_pos = nullptr; float* d_vel = nullptr;
};

__global__ void step_once(float* pos, float* vel, int n, float gx, float gy, float gz, float drag, float spring, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g[3] = {gx, gy, gz};
    for (int a = 0; a < 3; ++a) {
        float p = pos[3 * i + a], v = vel[3 * i + a];
        float acc = g[a] - spring * p - drag * v;
        v += acc * dt;
        p += v * dt;
        pos[3 * i + a] = p; vel[3 * i + a] = v;
    }
}

Sim* sim_create(int n, float gx, float gy, float gz, float drag, float spring) {
    Sim* s = new Sim;
    s->n = n; s->gx = gx; s->gy = gy; s->gz = gz; s->drag = drag; s->spring = spring;
    size_t b = (size_t)n * 3 * sizeof(float);
    cudaMalloc(&s->d_pos, b ? b : 4);
    cudaMalloc(&s->d_vel, b ? b : 4);
    cudaMemset(s->d_pos, 0, b ? b : 4);
    cudaMemset(s->d_vel, 0, b ? b : 4);
    return s;
}

void sim_set_state(Sim* s, const float* h_pos, const float* h_vel) {
    size_t b = (size_t)s->n * 3 * sizeof(float);
    if (!b) return;
    cudaMemcpy(s->d_pos, h_pos, b, cudaMemcpyHostToDevice);
    cudaMemcpy(s->d_vel, h_vel, b, cudaMemcpyHostToDevice);
}

void sim_step(Sim* s, float dt, int steps) {
    if (s->n == 0) return;
    int blocks = (s->n + 255) / 256;
    for (int t = 0; t < steps; ++t)
        step_once<<<blocks, 256>>>(s->d_pos, s->d_vel, s->n, s->gx, s->gy, s->gz, s->drag, s->spring, dt);
}

void sim_get_positions(Sim* s, float* h_pos) {
    size_t b = (size_t)s->n * 3 * sizeof(float);
    if (b) cudaMemcpy(h_pos, s->d_pos, b, cudaMemcpyDeviceToHost);
}

void sim_destroy(Sim* s) {
    if (!s) return;
    cudaFree(s->d_pos); cudaFree(s->d_vel);
    delete s;
}
