#include "harness.cuh"
#include "user_kernel.cu"

static void run_case(int size, bool bench = false) {
    // The mid-size tests have a slightly positive mean, so a dropped chunk can never cancel out by luck.
    // The 16M benchmark uses zero-mean data, which keeps the running sum small (a plain sequential float sum
    // of a large positive total would lose precision and not be a fair baseline for the tolerance below).
    auto a = pz::rand_floats(size, bench ? -1.f : -0.9f, 1.f, 18 + size);
    double sum = 0, abs_sum = 0;
    for (float x : a) { sum += x; abs_sum += std::fabs((double)x); }

    int blocks = (int)std::min<unsigned>(pz::ceil_div(size, 256), 1024);
    pz::DBuf<float> d_a(a), d_out(1, 0.f);
    pz::launch_info(blocks, 256);
    pz::info("grid-stride needed", pz::ceil_div(size, 256) > 1024 ? "yes (grid capped at 1024)" : "no");
    reduce_sum<<<blocks, 256>>>(d_out.ptr(), d_a.ptr(), size);
    pz::sync();

    if (!bench) pz::show("a", a);
    // Summation order differs between GPU and CPU: allow 1e-5 of the sum of absolute values.
    pz::expect_close("out", d_out.host(), std::vector<float>{(float)sum}, 1, 1, 1e-5 * abs_sum, 0);
    pz::check_guards(d_out, "out");

    if (bench) {
        float* out = d_out.ptr();
        const float* in = d_a.ptr();
        pz::bench(std::to_string(size / (1 << 20)) + "M floats", 4.0 * size, 0, [&] {
            cudaMemsetAsync(out, 0, sizeof(float));
            reduce_sum<<<blocks, 256>>>(out, in, size);
        });
    }
}

int main(int argc, char** argv) {
    pz::add_test("size = 1000 (4 blocks, last one partial)", 25, [] { run_case(1000); });
    pz::add_test("size = 300000 (grid capped at 1024 blocks: grid-stride loop)", 35, [] { run_case(300000); });
    pz::add_test("size = 1 << 20", 20, [] { run_case(1 << 20); });
    pz::add_test("size = (1 << 24) + 3 (16M floats, benchmark)", 20, [] { run_case((1 << 24) + 3, true); }, true);
    return pz::run_all(argc, argv);
}
