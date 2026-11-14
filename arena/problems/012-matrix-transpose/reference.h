// CPU reference: out (cols x rows) = transpose of in (rows x cols), both row-major.
inline void reference(const float* input, float* output, int rows, int cols) {
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) output[(size_t)c * rows + r] = input[(size_t)r * cols + c];
}
