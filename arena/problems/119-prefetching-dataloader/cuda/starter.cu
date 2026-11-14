#include <cuda_runtime.h>
#include <cstddef>

// A data loader for a training job. The dataset sits in PINNED host memory (owned by the caller, valid until dl_destroy).
//
//   dl_create(h_data, num_samples, sample_floats, batch)
//                  h_data: num_samples x sample_floats floats, pinned host memory. 1 <= batch <= num_samples.
//   dl_next(l)     returns a DEVICE pointer to the next batch: batch x sample_floats floats. Call number j (from 0) returns the
//                  circular window of samples j*batch .. j*batch+batch-1 (mod num_samples): the dataset wraps around.
//                  The pointer stays valid until the next dl_next / dl_destroy. After each call the caller queues kernels that
//                  READ the batch on the legacy default stream (stream 0), possibly long-running ones.
//   dl_destroy(l)  releases everything.
//
// Contract you must honour: (1) when dl_next returns, a kernel queued on stream 0 must already see the complete batch (but dl_next
// itself need not wait for the copy); (2) never overwrite the memory behind a pointer you handed out while the caller's
// kernels queued before the next dl_next call may still be reading it.
// Budget: each batch crosses PCIe once, a few device buffers, a few cudaMalloc calls, a few memcpy calls per batch.
struct Loader {
    // TODO
};

Loader* dl_create(const float* h_data, int num_samples, int sample_floats, int batch) {
    // TODO
    return new Loader;
}

const float* dl_next(Loader* l) {
    // TODO
    return nullptr;
}

void dl_destroy(Loader* l) {
    delete l;
}
