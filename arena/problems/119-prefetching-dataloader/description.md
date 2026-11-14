You are building the data loader of a training job. The dataset (images, tokens, features: `sample_floats` floats per sample) sits in **pinned host memory**, far too large to live on the GPU. Every training step the model needs the next batch **on the device**, and the step itself (forward, backward, optimizer) keeps the GPU busy for a while. A loader that copies the batch when asked makes every step wait for PCIe; a good loader copies the *next* batch while the GPU is still working on the *current* one, so the copy is hidden behind the compute. That overlap is the whole point of this problem.

The judge plays the role of the training loop. After each `dl_next` it launches a "training step" kernel on the **legacy default stream (stream 0)** that first computes for a while and then **reads** the whole batch you returned. Your loader must make that safe without ever making the caller wait for anything it does not have to wait for.

## API
```cpp
struct Loader;                                 // you define it: device buffers, a copy stream, events

// h_data: num_samples x sample_floats floats in PINNED host memory (cudaHostAlloc), owned by the caller and valid until dl_destroy.
// 1 <= batch <= num_samples.
Loader* dl_create(const float* h_data, int num_samples, int sample_floats, int batch);

// Returns a DEVICE pointer to the next batch: batch x sample_floats floats. Call number j (the first call is j = 0) returns the
// circular window of samples j*batch, ..., j*batch + batch - 1 (indices modulo num_samples): the dataset wraps around, a batch may
// straddle the end, and nothing is shuffled. The pointer stays valid until the next dl_next / dl_destroy call.
// What the caller does with it: right AFTER dl_next returns it queues kernels on stream 0 that read the batch (and may run for a
// long time). dl_next itself must NOT wait for the GPU to finish those kernels, and need not wait for its own copies either.
const float* dl_next(Loader* l);

void dl_destroy(Loader* l);                    // waits for outstanding work and frees everything
```
All functions have C++ linkage and are called from one host thread.

## Requirements
### Functional
- **Ready when read:** a kernel queued on stream 0 right after `dl_next` returns must see the complete batch. If the copy is still running, stream 0 must wait for it (an event + `cudaStreamWaitEvent`), the host must not.
- **Not overwritten while read:** you may reuse the memory behind an earlier pointer only after the caller's work queued before the current `dl_next` call has finished (an event recorded on stream 0 that your copy stream waits for).
- The contents must be exactly the samples named above, including batches that wrap around the end of the dataset, batch = whole dataset, batch = 1, and sample sizes that are not multiples of anything.
- `dl_create` followed directly by `dl_destroy` (no `dl_next`) and a single `dl_next` must work and leave nothing behind.

### Non-functional
- Judge-enforced budget (see the resources card). With `batch_bytes` = `4 * batch * sample_floats` and `calls` = the number of `dl_next` calls (plus 2):
  - host→device traffic at most `(calls + 2) * batch_bytes + 4 KB`: each batch crosses PCIe once, and you may be at most one batch ahead,
  - peak device memory at most `4 * batch_bytes + 1 MB` (a couple of buffers, not the dataset),
  - at most 8 device allocations,
  - at most `2 * calls + 8` memcpy calls: a wrapped batch is two contiguous copies, **not one copy per sample**,
  - at most `2 * batch_bytes + 1 MB` of extra pinned host memory,
  - no device memory left allocated after `dl_destroy`.
- Only CUDA runtime + device code; no external libraries. The counters work by intercepting the CUDA runtime memory API (an honor system for learning, not a contest).
- Performance is measured on a training run: a 256 MB dataset (65,536 samples of 1,024 floats), 2 MB batches (512 samples), 300 steps of 100 microseconds each, create and destroy included. The copy of a batch takes about 85 us at the pinned PCIe rate (24 GB/s), so a loader that overlaps copy and compute can approach `300 x 100 us` and one that does not pays `300 x (100 + 85) us`.

## Example
```
dl_create(dataset of 5 samples x 2 floats, sample s = [10s, 10s+1], batch = 2)
dl_next() -> [[0,1], [10,11]]
dl_next() -> [[20,21], [30,31]]
dl_next() -> [[40,41], [0,1]]            (wraps around the end of the dataset)
dl_next() -> [[10,11], [20,21]]
dl_destroy()

dl_create(dataset of 4 samples x 3 floats, batch = 4)        (second example: the batch is the whole dataset)
dl_next() -> [[0,1,2], [10,11,12], [20,21,22], [30,31,32]]
dl_next() -> the same four samples again;  dl_next() -> and again
```

## Constraints
- 1 ≤ num_samples ≤ 4,000,000, 1 ≤ sample_floats ≤ 65,536
- 1 ≤ batch ≤ num_samples, with batch * sample_floats ≤ 16,000,000
- The dataset is at most 1 GB of pinned memory
