#include "matmul.cuh"

// Each thread computes one element C[row][col] as the dot product of row `row`
// of A with column `col` of B. Threads are numbered in row-major order, so
// neighboring threads in a warp read neighboring elements of B.
__global__ void matmul_kernel(const float *A, const float *B, float *C, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n * n) {
        return;
    }
    const size_t row = idx / n;
    const size_t col = idx % n;

    float sum = 0.0f;
    for (size_t k = 0; k < n; ++k) {
        sum += A[row * n + k] * B[k * n + col];
    }
    C[idx] = sum;
}

// One thread per element of C: n * n threads in total, rounded up to whole blocks.
void matmul(const float *A, const float *B, float *C, size_t n, unsigned int threads_per_block) {
    const unsigned int num_blocks =
        static_cast<unsigned int>((n * n + threads_per_block - 1) / threads_per_block);
    matmul_kernel<<<num_blocks, threads_per_block>>>(A, B, C, n);
}
