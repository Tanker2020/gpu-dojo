// CPU reference: out[i] = max(x[i .. i + W - 1]) with a monotonic deque (indices in an array, head/tail pointers), O(N).
inline void reference(const float* x, float* out, int N, int W) {
    std::vector<int> dq(N);
    int head = 0, tail = 0;
    for (int i = 0; i < N; ++i) {
        while (tail > head && x[dq[tail - 1]] <= x[i]) --tail;
        dq[tail++] = i;
        if (dq[head] <= i - W) ++head;
        if (i >= W - 1) out[i - W + 1] = x[dq[head]];
    }
}
