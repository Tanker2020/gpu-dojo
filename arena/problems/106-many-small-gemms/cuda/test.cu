#include "harness.cuh"
#include "design.cuh"
#include "reference.h"

void solve(const float* h_A, const float* h_B, float* h_C, const int* h_dims, int count);

// mode 0: random dims 1..32; mode 1: all 1x1x1; mode 2: all 32x32x32
static void run_case(const std::string& name, int count, int mode, const std::vector<int>* litd = nullptr,
                     const std::vector<float>* litA = nullptr, const std::vector<float>* litB = nullptr, bool heavy = false) {
    std::mt19937 g(1234 + count + mode);
    std::vector<int> dims(3 * (size_t)count);
    size_t na = 0, nb = 0, nc = 0;
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < 3; ++j) dims[3 * i + j] = litd ? (*litd)[3 * i + j] : mode == 1 ? 1 : mode == 2 ? 32 : 1 + (int)(g() % 32);
        int M = dims[3 * i], K = dims[3 * i + 1], N = dims[3 * i + 2];
        na += (size_t)M * K; nb += (size_t)K * N; nc += (size_t)M * N;
    }
    std::vector<float> A(na), B(nb), exp(nc);
    for (size_t i = 0; i < na; ++i) A[i] = litA ? (*litA)[i] : (float)((int)(g() % 17) - 8);
    for (size_t i = 0; i < nb; ++i) B[i] = litB ? (*litB)[i] : (float)((int)(g() % 17) - 8);
    reference(A.data(), B.data(), exp.data(), dims.data(), count);
    std::vector<float> got(nc, 0.f);
    std::vector<float> canary_buf(nc + 16, 0.f);
    std::fill(canary_buf.begin(), canary_buf.end(), 3.4e38f);
    pz::param("count", std::to_string(count));
    if (count <= 4) { pz::show("h_dims", dims); pz::show("h_A", A); pz::show("h_B", B); }
    arena::var("count", count);
    arena::var("input_bytes", 4.0 * (na + nb) + 12.0 * count);
    arena::var("c_bytes", 4.0 * nc);
    arena::tracked(name, [&] { solve(A.data(), B.data(), canary_buf.data(), dims.data(), count); });
    got.assign(canary_buf.begin(), canary_buf.begin() + nc);
    pz::expect_equal("h_C", got, exp);
    bool canary = true;
    for (int i = 0; i < 16; ++i) canary &= (canary_buf[nc + i] == 3.4e38f);
    pz::expect_true("h_C bounds", canary, canary ? "no writes past the end of h_C" : "something wrote past the end of h_C");
    if (heavy) arena::bench_wall(name, 4.0 * (na + nb + nc), 2.0 * (double)na, [&] { solve(A.data(), B.data(), canary_buf.data(), dims.data(), count); }, 7);
}

#include "user_kernel.cu"

int main(int argc, char** argv) {
    std::vector<int> d1{2, 2, 2, 1, 3, 1}, d2{1, 1, 1};
    std::vector<float> a1{1, 2, 3, 4, 1, 2, 3}, b1{5, 6, 7, 8, 4, 5, 6}, a2{3}, b2{4};
    pz::add_test("Example 1", 1, [=] { run_case("Example 1", 2, 0, &d1, &a1, &b1); }, false, true);
    pz::add_test("Example 2", 1, [=] { run_case("Example 2", 1, 0, &d2, &a2, &b2); }, false, true);
    pz::add_test("count = 1, 32 x 32 x 32", 1, [] { run_case("count = 1, 32 x 32 x 32", 1, 2); });
    pz::add_test("count = 500, all 1 x 1 x 1", 1, [] { run_case("count = 500, all 1 x 1 x 1", 500, 1); });
    pz::add_test("count = 257, mixed sizes", 1, [] { run_case("count = 257, mixed sizes", 257, 0); });
    pz::add_test("count = 3,000, mixed sizes", 1, [] { run_case("count = 3,000, mixed sizes", 3000, 0); });
    pz::add_test("count = 10,000, mixed sizes", 1, [] { run_case("count = 10,000, mixed sizes", 10000, 0, nullptr, nullptr, nullptr, true); }, true);
    return pz::run_all(argc, argv);
}
