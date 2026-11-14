#include <cuda_runtime.h>
#include <cstddef>

// Time-series rollups for a fleet of sensors. All arrays you receive are HOST pointers.
//
//   ts_create(num_sensors, num_buckets, bucket_width)
//        Time is cut into buckets of bucket_width time units: a reading at time t belongs to bucket t / bucket_width. Readings
//        always have 0 <= sensor < num_sensors and 0 <= time < num_buckets * bucket_width. num_sensors * num_buckets <= 16,000,000.
//   ts_ingest(ts, sensor, time, value, n)
//        n readings in ANY order (several may share a sensor and a time). Values are floats.
//   ts_query(ts, q, s_lo, s_hi, b_lo, b_hi, count, sum, min, max)
//        q queries, evaluated against everything ingested so far. Query i selects the readings of the sensors s_lo[i]..s_hi[i]
//        and of the buckets b_lo[i]..b_hi[i] (all four bounds inclusive, in range, lo <= hi) and returns their count (int64), sum
//        (double), min and max (float) in count[i], sum[i], min[i], max[i]. No readings selected: count = 0, sum = 0, min = max = 0.
//   ts_destroy(ts)
//
// Budget: every reading crosses PCIe once, only query results come back, device memory proportional to the grid.
struct TS {
    // TODO
};

TS* ts_create(int num_sensors, int num_buckets, int bucket_width) {
    // TODO
    return new TS;
}

void ts_ingest(TS* ts, const int* h_sensor, const int* h_time, const float* h_value, int n) {
    // TODO
}

void ts_query(TS* ts, int q, const int* h_s_lo, const int* h_s_hi, const int* h_b_lo, const int* h_b_hi,
              long long* h_count, double* h_sum, float* h_min, float* h_max) {
    // TODO
}

void ts_destroy(TS* ts) {
    delete ts;
}
