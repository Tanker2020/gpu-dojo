#include "harness.cuh"
#include "user_kernel.cu"

static void run_case(int size, int T) {
    int n = size * size;
    auto a = pz::arange(n);
    std::vector<float> expected(n);
    for (int i = 0; i < n; ++i) expected[i] = a[i] + 10.0f;

    pz::DBuf<float> d_a(a), d_out(n);
    dim3 block(T, T);
    pz::launch_info(dim3(1), block);
    add_ten_2d<<<1, block>>>(d_out.ptr(), d_a.ptr(), size);
    pz::sync();

    pz::show("a", a, size, size);
    pz::expect_close("out", d_out.host(), expected, size, size);
    pz::check_guards(d_out, "out");
}

int main(int argc, char** argv) {
    pz::add_test("size = 2, block 3x3", 30, [] { run_case(2, 3); });
    pz::add_test("size = 5, block 8x8", 30, [] { run_case(5, 8); });
    pz::add_test("size = 30, block 32x32", 40, [] { run_case(30, 32); });
    return pz::run_all(argc, argv);
}
