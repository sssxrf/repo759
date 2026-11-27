#include "stencil.cuh"

// Each block computes blockDim.x consecutive outputs. Dynamic shared memory
// holds, one after another:
//   s_mask   : the whole mask                                  (2R + 1 floats)
//   s_image  : the image elements this block needs, i.e. its
//              own elements plus R on each side ("halo")       (blockDim.x + 2R floats)
//   s_output : this block's outputs before they are written    (blockDim.x floats)
//              back to global memory
// Image elements outside [0, n - 1] are treated as 1.
__global__ void stencil_kernel(const float *image, const float *mask, float *output, unsigned int n,
                               unsigned int R) {
    extern __shared__ float shmem[];
    const unsigned int mask_len = 2 * R + 1;
    const unsigned int tile_len = blockDim.x + 2 * R;
    float *s_mask = shmem;
    float *s_image = s_mask + mask_len;
    float *s_output = s_image + tile_len;

    const unsigned int tid = threadIdx.x;
    const unsigned int block_start = blockIdx.x * blockDim.x;
    const unsigned int i = block_start + tid;

    // Load the mask and the image tile; each thread loads every blockDim.x-th entry.
    for (unsigned int k = tid; k < mask_len; k += blockDim.x) {
        s_mask[k] = mask[k];
    }
    for (unsigned int k = tid; k < tile_len; k += blockDim.x) {
        // s_image[k] holds image[block_start - R + k].
        const long long g = static_cast<long long>(block_start) + k - R;
        s_image[k] = (g >= 0 && g < n) ? image[g] : 1.0f;
    }
    __syncthreads(); // the whole tile must be loaded before anyone reads it

    if (i < n) {
        // output[i] = sum over j = -R..R of image[i + j] * mask[j + R].
        // image[i + j] is s_image[tid + j + R].
        float sum = 0.0f;
        for (unsigned int m = 0; m < mask_len; ++m) {
            sum += s_image[tid + m] * s_mask[m];
        }
        s_output[tid] = sum;
        output[i] = s_output[tid];
    }
}

// One thread per output element; the shared memory size matches the layout above.
__host__ void stencil(const float *image,
                      const float *mask,
                      float *output,
                      unsigned int n,
                      unsigned int R,
                      unsigned int threads_per_block) {
    const unsigned int num_blocks = (n + threads_per_block - 1) / threads_per_block;
    const size_t shared_bytes = ((2 * R + 1) + (threads_per_block + 2 * R) + threads_per_block) * sizeof(float);
    stencil_kernel<<<num_blocks, threads_per_block, shared_bytes>>>(image, mask, output, n, R);
}
