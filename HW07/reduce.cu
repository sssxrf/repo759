#include <utility>

#include "reduce.cuh"

// Smallest power of two that is >= x (x >= 1).
__host__ __device__ static unsigned int next_pow2(unsigned int x) {
    unsigned int p = 1;
    while (p < x) {
        p <<= 1;
    }
    return p;
}

// Reduction #4, "first add during load": each block sums 2 * blockDim.x input
// elements and writes its partial sum to g_odata[blockIdx.x].
//
// Each thread adds two input elements while loading them into shared memory
// (so half as many blocks are needed), then the block halves the number of
// active threads each step, with thread tid adding in the value s places away
// (sequential addressing), until sdata[0] holds the block's sum.
//
// Shared memory has next_pow2(blockDim.x) floats; any slots beyond blockDim.x
// are set to 0, so the halving also works when blockDim.x is not a power of 2.
__global__ void reduce_kernel(float *g_idata, float *g_odata, unsigned int n) {
    extern __shared__ float sdata[];
    const unsigned int tid = threadIdx.x;
    const unsigned int i = blockIdx.x * (2 * blockDim.x) + tid;
    const unsigned int p = next_pow2(blockDim.x);

    // First add during load; elements past the end of the input count as 0.
    float sum = 0.0f;
    if (i < n) {
        sum = g_idata[i];
    }
    if (i + blockDim.x < n) {
        sum += g_idata[i + blockDim.x];
    }
    sdata[tid] = sum;
    if (tid + blockDim.x < p) {
        sdata[tid + blockDim.x] = 0.0f;
    }
    __syncthreads();

    for (unsigned int s = p / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        g_odata[blockIdx.x] = sdata[0];
    }
}

// Calls reduce_kernel until one value is left. Each call turns n values into one
// partial sum per block; the partial sums then become the input of the next
// call, so *input and *output are swapped after every call. When the loop ends,
// *input points to the array whose first element is the total.
__host__ void reduce(float **input, float **output, unsigned int N, unsigned int threads_per_block) {
    const size_t shared_bytes = next_pow2(threads_per_block) * sizeof(float);
    const unsigned int per_block = 2 * threads_per_block;

    unsigned int n = N;
    while (n > 1) {
        const unsigned int num_blocks = (n + per_block - 1) / per_block;
        reduce_kernel<<<num_blocks, threads_per_block, shared_bytes>>>(*input, *output, n);
        std::swap(*input, *output);
        n = num_blocks;
    }
    cudaDeviceSynchronize();
}
