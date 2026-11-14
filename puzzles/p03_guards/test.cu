#include "harness.cuh"
#include "user_kernel.cu"

static void run_case(int size, int threads) {
    auto a = pz::arange(size, 1);
    std::vector<float> expected(size);
    for (int i = 0; i < size; ++i) expected[i] = a[i] + 10.0f;

    pz::DBuf<float> d_a(a), d_out(size);
    pz::launch_info(1, threads);
    pz::info("extra threads", std::to_string(threads - size));
    add_ten_guarded<<<1, threads>>>(d_out.ptr(), d_a.ptr(), size);
    pz::sync();

    pz::show("a", a);
    pz::expect_close("out", d_out.host(), expected);
    pz::check_guards(d_out, "out");
}

int main(int argc, char** argv) {
    pz::add_test("size = 4, 8 threads", 30, [] { run_case(4, 8); });
    pz::add_test("size = 100, 128 threads", 30, [] { run_case(100, 128); });
    pz::add_test("size = 1000, 1024 threads", 40, [] { run_case(1000, 1024); });
    return pz::run_all(argc, argv);
}
