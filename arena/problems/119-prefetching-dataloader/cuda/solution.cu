#include <cuda_runtime.h>
#include <cstddef>

// Double-buffered prefetching loader. Two device buffers; a dedicated NON-BLOCKING copy stream always holds the copy of the
// batch after the one that was just handed out.
struct Loader {
    const float* data;
    long long N;
    int sf, B;
    float* buf[2];
    cudaStream_t copy_stream;
    cudaEvent_t ready[2];     // batch copy finished
    cudaEvent_t consumed;     // everything the caller queued on the default stream before a given dl_next call
    long long next_batch;     // the next batch to be handed out
    long long to_copy;        // the next batch that has to be copied
};

// Copies batch j into buf[j % 2] on the copy stream (two segments when it wraps around the end of the dataset).
static void start_copy(Loader* l, long long j) {
    float* dst = l->buf[j & 1];
    long long start = (j * l->B) % l->N;
    long long first = l->N - start < l->B ? l->N - start : l->B;
    size_t sb = (size_t)l->sf * sizeof(float);
    cudaMemcpyAsync(dst, l->data + (size_t)start * l->sf, (size_t)first * sb, cudaMemcpyHostToDevice, l->copy_stream);
    if (first < l->B)
        cudaMemcpyAsync(dst + (size_t)first * l->sf, l->data, (size_t)(l->B - first) * sb, cudaMemcpyHostToDevice, l->copy_stream);
    cudaEventRecord(l->ready[j & 1], l->copy_stream);
}

Loader* dl_create(const float* h_data, int num_samples, int sample_floats, int batch) {
    Loader* l = new Loader;
    l->data = h_data; l->N = num_samples; l->sf = sample_floats; l->B = batch;
    size_t bytes = (size_t)batch * sample_floats * sizeof(float);
    cudaMalloc(&l->buf[0], bytes);
    cudaMalloc(&l->buf[1], bytes);
    cudaStreamCreateWithFlags(&l->copy_stream, cudaStreamNonBlocking);   // a blocking stream would serialize with the default stream
    cudaEventCreateWithFlags(&l->ready[0], cudaEventDisableTiming);
    cudaEventCreateWithFlags(&l->ready[1], cudaEventDisableTiming);
    cudaEventCreateWithFlags(&l->consumed, cudaEventDisableTiming);
    l->next_batch = 0;
    start_copy(l, 0);
    l->to_copy = 1;
    return l;
}

const float* dl_next(Loader* l) {
    long long j = l->next_batch++;
    float* out = l->buf[j & 1];
    // 1. the caller's kernels (queued on the default stream after this call returns) must see the finished copy
    cudaStreamWaitEvent(0, l->ready[j & 1], 0);
    // 2. the buffer that held batch j-1 may be overwritten only after the caller's work on it (queued before this call) is done
    cudaEventRecord(l->consumed, 0);
    cudaStreamWaitEvent(l->copy_stream, l->consumed, 0);
    // 3. prefetch the batch after this one into that buffer; it overlaps with the caller's work on `out`
    start_copy(l, j + 1);
    return out;
}

void dl_destroy(Loader* l) {
    cudaStreamSynchronize(l->copy_stream);
    cudaDeviceSynchronize();
    cudaFree(l->buf[0]); cudaFree(l->buf[1]);
    cudaEventDestroy(l->ready[0]); cudaEventDestroy(l->ready[1]); cudaEventDestroy(l->consumed);
    cudaStreamDestroy(l->copy_stream);
    delete l;
}
