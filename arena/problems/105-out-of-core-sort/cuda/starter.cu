#include <cuda_runtime.h>
#include <cstdint>

// TODO: a GPU sort for chunks that fit the device budget (for example an LSD radix sort), and a plan for
// combining the sorted chunks without ever holding more than 256 MB on the device.

// h_data: HOST pointer to PINNED memory, n uint32, sorted IN PLACE (ascending). n can be up to 2^28 (1 GiB).
// Extra host memory is allowed (pinned scratch counts, see the limits). Device memory budget: 256 MB.
void solve(uint32_t* h_data, long long n) {
    // TODO
}
