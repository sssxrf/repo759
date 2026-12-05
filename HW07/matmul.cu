#include "matmul.cuh"

// Tiled matrix multiplication C = A B for n x n row-major matrices.
//
// Each block computes one block_dim x block_dim tile of C, one element per
// thread. It walks along the row of tiles of A and the column of tiles of B:
// for every step, the block copies one tile of A and one tile of B into shared
// memory, then each thread adds up its part of the dot product from those
// tiles. Every element loaded from global memory is reused block_dim times.
// Elements past the edge of the matrices are loaded as 0, so n does not have to
// be a multiple of block_dim.
template <typename T>
__global__ void matmul_kernel(const T *A, const T *B, T *C, unsigned int n) {
    // Dynamic shared memory is declared as raw bytes so the kernel can be
    // instantiated for several types; it holds the tile of A, then the tile of B.
    extern __shared__ __align__(16) unsigned char smem[];
    const unsigned int bd = blockDim.x;
    T *As = reinterpret_cast<T *>(smem);
    T *Bs = As + bd * bd;

    const unsigned int tx = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    const unsigned int row = blockIdx.y * bd + ty;
    const unsigned int col = blockIdx.x * bd + tx;

    T sum = 0;
    const unsigned int num_tiles = (n + bd - 1) / bd;
    for (unsigned int t = 0; t < num_tiles; ++t) {
        // Each thread loads one element of the A tile and one of the B tile.
        const unsigned int a_col = t * bd + tx;
        const unsigned int b_row = t * bd + ty;
        As[ty * bd + tx] = (row < n && a_col < n) ? A[row * n + a_col] : T(0);
        Bs[ty * bd + tx] = (b_row < n && col < n) ? B[b_row * n + col] : T(0);
        __syncthreads(); // both tiles must be complete before they are used

        for (unsigned int k = 0; k < bd; ++k) {
            sum += As[ty * bd + k] * Bs[k * bd + tx];
        }
        __syncthreads(); // finish using the tiles before they are overwritten
    }

    if (row < n && col < n) {
        C[row * n + col] = sum;
    }
}

// One call to matmul_kernel with a 2D grid of block_dim x block_dim blocks.
template <typename T>
static void matmul_tiled(const T *A, const T *B, T *C, unsigned int n, unsigned int block_dim) {
    const unsigned int tiles = (n + block_dim - 1) / block_dim;
    const dim3 block(block_dim, block_dim);
    const dim3 grid(tiles, tiles);
    const size_t shared_bytes = 2 * block_dim * block_dim * sizeof(T);
    matmul_kernel<T><<<grid, block, shared_bytes>>>(A, B, C, n);
    cudaDeviceSynchronize();
}

__host__ void matmul_1(const int *A, const int *B, int *C, unsigned int n, unsigned int block_dim) {
    matmul_tiled(A, B, C, n, block_dim);
}

__host__ void matmul_2(const float *A, const float *B, float *C, unsigned int n,
                       unsigned int block_dim) {
    matmul_tiled(A, B, C, n, block_dim);
}

__host__ void matmul_3(const double *A, const double *B, double *C, unsigned int n,
                       unsigned int block_dim) {
    matmul_tiled(A, B, C, n, block_dim);
}
