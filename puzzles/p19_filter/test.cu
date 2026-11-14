#include "harness.cuh"
#include "user_kernel.cu"

static void run_case(int size, bool bench = false) {
    auto a = pz::rand_floats(size, -1.f, 1.f, 19 + size);
    std::vector<float> expected;
    for (float x : a) if (x > 0.f) expected.push_back(x);
    std::sort(expected.begin(), expected.end());

    int blocks = pz::ceil_div(size, 256);
    pz::DBuf<float> d_a(a), d_out(size);
    pz::DBuf<int> d_count(1, 0);
    pz::launch_info(blocks, 256);
    pz::info("positive elements expected", std::to_string(expected.size()));
    filter_positive<<<blocks, 256>>>(d_out.ptr(), d_count.ptr(), d_a.ptr(), size);
    pz::sync();

    int count = d_count.host()[0];
    std::vector<float> got_all = d_out.host();
    bool count_ok = count == (int)expected.size();
    if (!bench) pz::show("a", a);
    pz::expect_true("count", count_ok,
                    count_ok ? "*count = " + std::to_string(count)
                             : "*count is " + std::to_string(count) + " but there are " +
                                   std::to_string(expected.size()) + " elements > 0");
    if (count_ok) {
        // Order is up to you: sort what you wrote and compare with the sorted expectation.
        std::vector<float> got(got_all.begin(), got_all.begin() + count);
        std::sort(got.begin(), got.end());
        pz::expect_equal("out (sorted)", got, expected, 1, (int)expected.size());
    }
    pz::check_guards(d_out, "out");

    if (bench) {
        float* o = d_out.ptr();
        int* c = d_count.ptr();
        const float* in = d_a.ptr();
        pz::bench(std::to_string(size / (1 << 20)) + "M floats", 4.0 * size + 4.0 * expected.size(), 0, [&] {
            cudaMemsetAsync(c, 0, sizeof(int));
            filter_positive<<<blocks, 256>>>(o, c, in, size);
        });
    }
}

int main(int argc, char** argv) {
    pz::add_test("size = 10 (a single partial warp)", 20, [] { run_case(10); });
    pz::add_test("size = 1000 (4 blocks, last one partial)", 30, [] { run_case(1000); });
    pz::add_test("size = 5000 (20 blocks)", 20, [] { run_case(5000); });
    pz::add_test("size = 1 << 20", 15, [] { run_case(1 << 20); }, true);
    pz::add_test("size = 1 << 24 (16M floats, benchmark)", 15, [] { run_case(1 << 24, true); }, true);
    return pz::run_all(argc, argv);
}
