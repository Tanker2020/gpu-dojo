// Host reference for 113: n independent particles, semi-implicit Euler with gravity, linear drag and a spring to the origin.
// For every sub-step and every axis a:   acc = g[a] - spring * p[a] - drag * v[a];   v[a] += acc * dt;   p[a] += v[a] * dt;
// (velocity first, then the position with the NEW velocity). Particles never interact, so a reference may simulate any
// subset of them (the test driver compares a sample of a huge simulation). Positions/velocities are interleaved x, y, z.
#include <cstddef>
#include <vector>
struct RefSim {
    float g[3], drag, spring;
    std::vector<float> pos, vel;                        // 3 floats per simulated particle
    RefSim(float gx, float gy, float gz, float dr, float sp) : g{gx, gy, gz}, drag(dr), spring(sp) {}
    void set_state(const float* p, const float* v, size_t count) { pos.assign(p, p + 3 * count); vel.assign(v, v + 3 * count); }
    void step(float dt, int steps) {
        size_t cnt = pos.size() / 3;
        for (size_t i = 0; i < cnt; ++i)
            for (int a = 0; a < 3; ++a) {
                float p = pos[3 * i + a], v = vel[3 * i + a];
                for (int s = 0; s < steps; ++s) {
                    float acc = g[a] - spring * p - drag * v;
                    v += acc * dt;
                    p += v * dt;
                }
                pos[3 * i + a] = p; vel[3 * i + a] = v;
            }
    }
};
