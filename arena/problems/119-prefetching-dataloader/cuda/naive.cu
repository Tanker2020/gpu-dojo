#include <cuda_runtime.h>
#include <cstddef>

// Design 1: one device buffer, a synchronous copy inside every dl_next. Correct and within every limit, but the copy of a batch
// and the caller's work on the previous batch never overlap: every batch costs copy time + compute time.
struct Loader {
    const float* data;
    long long N;
    int sf, B;
    float* buf;
    long long next_batch;
};

Loader* dl_create(const float* h_data, int num_samples, int sample_floats, int batch) {
    Loader* l = new Loader;
    l->data = h_data; l->N = num_samples; l->sf = sample_floats; l->B = batch; l->next_batch = 0;
    cudaMalloc(&l->buf, (size_t)batch * sample_floats * sizeof(float));
    return l;
}

const float* dl_next(Loader* l) {
    long long j = l->next_batch++;
    long long start = (j * l->B) % l->N;
    long long first = l->N - start < l->B ? l->N - start : l->B;
    size_t sb = (size_t)l->sf * sizeof(float);
    // cudaMemcpy on the default stream waits for the caller's kernels of the previous batch, then blocks the host until done
    cudaMemcpy(l->buf, l->data + (size_t)start * l->sf, (size_t)first * sb, cudaMemcpyHostToDevice);
    if (first < l->B)
        cudaMemcpy(l->buf + (size_t)first * l->sf, l->data, (size_t)(l->B - first) * sb, cudaMemcpyHostToDevice);
    return l->buf;
}

void dl_destroy(Loader* l) {
    cudaFree(l->buf);
    delete l;
}
