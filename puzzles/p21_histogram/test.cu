#include "harness.cuh"
#include "user_kernel.cu"

// mode 0: uniform random bytes; mode 1: skewed (90% are the value 77, the rest uniform)
static void run_case(int size, int mode, const char* bench_name = nullptr) {
    auto r = pz::rand_ints(size, 0, 255, 21 + size + mode);
    auto pick = pz::rand_ints(size, 0, 9, 777 + size);
    std::vector<unsigned char> data(size);
    std::vector<unsigned int> expected(256, 0);
    for (int i = 0; i < size; ++i) {
        unsigned char v = (unsigned char)(int)r[i];
        if (mode == 1 && pick[i] != 0) v = 77;      // 9 out of 10 elements
        data[i] = v;
        expected[v]++;
    }

    int blocks = (int)std::min<unsigned>(pz::ceil_div(size, 256), 512);
    pz::DBuf<unsigned char> d_data(data);
    pz::DBuf<unsigned int> d_bins(256, 0u);
    pz::launch_info(blocks, 256);
    pz::info("input", mode == 0 ? "uniform random bytes" : "skewed: 90% of the bytes equal 77");
    pz::info("grid-stride needed", pz::ceil_div(size, 256) > 512 ? "yes (grid capped at 512)" : "no");
    histogram<<<blocks, 256>>>(d_bins.ptr(), d_data.ptr(), size);
    pz::sync();

    if (size <= 4096) pz::show("data (as numbers)", std::vector<int>(data.begin(), data.end()));
    std::vector<unsigned int> got = d_bins.host();
    pz::expect_equal("bins", got, expected, 16, 16);
    long long total = 0;
    for (unsigned v : got) total += v;
    pz::expect_true("total count", total == size,
                    "the bins add up to " + std::to_string(total) + ", expected " + std::to_string(size));
    pz::check_guards(d_bins, "bins");

    if (bench_name) {
        unsigned int* b = d_bins.ptr();
        const unsigned char* in = d_data.ptr();
        pz::bench(bench_name, (double)size, 0, [&] {
            cudaMemsetAsync(b, 0, 256 * sizeof(unsigned int));
            histogram<<<blocks, 256>>>(b, in, size);
        });
    }
}

int main(int argc, char** argv) {
    pz::add_test("size = 100 (one block, mostly idle threads)", 15, [] { run_case(100, 0); });
    pz::add_test("size = 100000, uniform random bytes", 20, [] { run_case(100000, 0); });
    pz::add_test("size = 100000, skewed (90% one value: heavy contention)", 20, [] { run_case(100000, 1); });
    pz::add_test("size = 300000 (grid capped at 512 blocks: grid-stride loop)", 25, [] { run_case(300000, 0); });
    pz::add_test("size = 1 << 26, uniform random (64 MB benchmark)", 10, [] { run_case(1 << 26, 0, "64M random"); }, true);
    pz::add_test("size = 1 << 26, skewed (64 MB benchmark)", 10, [] { run_case(1 << 26, 1, "64M skewed"); }, true);
    return pz::run_all(argc, argv);
}
