#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

// The state (positions and velocities, 3 floats per particle) lives on the device from sim_set_state on. Particles never
// interact, so ALL sub-steps of one sim_step call can run inside ONE kernel: each thread loads its particle once, advances it
// `steps` times in registers and stores it once. That turns `steps` passes over 24n bytes of memory into one pass.
// Only positions travel back to the host, and only when asked for.
struct Sim {
    int n;
    float gx, gy, gz, drag, spring;
    float* d_pos = nullptr; float* d_vel = nullptr;      // interleaved xyz
};

__global__ void step_fused(float* pos, float* vel, int n, float gx, float gy, float gz, float drag, float spring, float dt, int steps) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float p[3] = {pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]};
        float v[3] = {vel[3 * i], vel[3 * i + 1], vel[3 * i + 2]};
        const float g[3] = {gx, gy, gz};
        for (int s = 0; s < steps; ++s) {
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                float acc = g[a] - spring * p[a] - drag * v[a];
                v[a] += acc * dt;
                p[a] += v[a] * dt;
            }
        }
        for (int a = 0; a < 3; ++a) { pos[3 * i + a] = p[a]; vel[3 * i + a] = v[a]; }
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
    if (steps <= 0 || s->n == 0) return;
    int blocks = (s->n + 255) / 256;
    step_fused<<<blocks, 256>>>(s->d_pos, s->d_vel, s->n, s->gx, s->gy, s->gz, s->drag, s->spring, dt, steps);   // asynchronous
}

void sim_get_positions(Sim* s, float* h_pos) {
    size_t b = (size_t)s->n * 3 * sizeof(float);
    if (b) cudaMemcpy(h_pos, s->d_pos, b, cudaMemcpyDeviceToHost);        // 12n bytes, in stream order after the kernels
}

void sim_destroy(Sim* s) {
    if (!s) return;
    cudaFree(s->d_pos); cudaFree(s->d_vel);
    delete s;
}
