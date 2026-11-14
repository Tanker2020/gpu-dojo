#include "harness.cuh"
#include "user_kernel.cu"

static void run_case(int size, int T) {
    auto a = pz::arange(size, 1);                        // 1, 2, 3, ...
    auto b = pz::arange(size, 0);
    for (auto& x : b) x *= 100.f;                        // 0, 100, 200, ...  (so a/b mix-ups are obvious)
    std::vector<float> expected((size_t)size * size);
    for (int r = 0; r < size; ++r)
        for (int c = 0; c < size; ++c) expected[(size_t)r * size + c] = a[c] + b[r];

    pz::DBuf<float> d_a(a), d_b(b), d_out((size_t)size * size);
    dim3 block(T, T);
    pz::launch_info(dim3(1), block);
    broadcast_add<<<1, block>>>(d_out.ptr(), d_a.ptr(), d_b.ptr(), size);
    pz::sync();

    pz::show("a (row vector)", a, 1, size);
    pz::show("b (column vector)", b, size, 1);
    pz::expect_close("out", d_out.host(), expected, size, size);
    pz::check_guards(d_out, "out");
}

int main(int argc, char** argv) {
    pz::add_test("size = 2, block 3x3", 30, [] { run_case(2, 3); });
    pz::add_test("size = 6, block 8x8", 30, [] { run_case(6, 8); });
    pz::add_test("size = 31, block 32x32", 40, [] { run_case(31, 32); });
    return pz::run_all(argc, argv);
}
