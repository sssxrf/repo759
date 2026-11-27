#include <cstdlib>
#include <iostream>
#include <random>
#include <string>

#include "stencil.cuh"

// Exits with a message if a CUDA call failed.
static void check(cudaError_t err, const char *what) {
    if (err != cudaSuccess) {
        std::cerr << what << " failed: " << cudaGetErrorString(err) << "\n";
        std::exit(1);
    }
}

int main(int argc, char *argv[]) {
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0] << " n R threads_per_block\n";
        return 1;
    }
    const unsigned int n = std::stoul(argv[1]);
    const unsigned int R = std::stoul(argv[2]);
    const unsigned int threads_per_block = std::stoul(argv[3]);
    if (n == 0 || R == 0 || threads_per_block > 1024 || threads_per_block < 2 * R + 1) {
        std::cerr << "n and R must be positive, and threads_per_block must be in [2R + 1, 1024].\n";
        return 1;
    }
    const unsigned int mask_len = 2 * R + 1;
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);

    // image (length n) and mask (length 2R + 1) with random floats in [-1, 1].
    float *image = new float[n];
    float *output = new float[n];
    float *mask = new float[mask_len];
    std::mt19937 gen(std::random_device{}());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (unsigned int i = 0; i < n; ++i) {
        image[i] = dist(gen);
    }
    for (unsigned int i = 0; i < mask_len; ++i) {
        mask[i] = dist(gen);
    }

    // Device copies of image and mask, and space for output.
    float *d_image, *d_mask, *d_output;
    check(cudaMalloc(&d_image, bytes), "cudaMalloc(image)");
    check(cudaMalloc(&d_mask, mask_len * sizeof(float)), "cudaMalloc(mask)");
    check(cudaMalloc(&d_output, bytes), "cudaMalloc(output)");
    check(cudaMemcpy(d_image, image, bytes, cudaMemcpyHostToDevice), "copy image to device");
    check(cudaMemcpy(d_mask, mask, mask_len * sizeof(float), cudaMemcpyHostToDevice), "copy mask to device");

    // Warm-up call with n = 1: it only writes output[0], which the real call
    // overwrites, and keeps the one-time kernel setup cost out of the timing.
    stencil(d_image, d_mask, d_output, 1, R, threads_per_block);
    check(cudaDeviceSynchronize(), "warm-up call");

    // Time the stencil call with CUDA events.
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    stencil(d_image, d_mask, d_output, n, R, threads_per_block);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    check(cudaGetLastError(), "stencil");

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    // Copy output back; print its last element, then the time (ms).
    check(cudaMemcpy(output, d_output, bytes, cudaMemcpyDeviceToHost), "copy output to host");
    std::cout << output[n - 1] << "\n";
    std::cout << ms << "\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_image);
    cudaFree(d_mask);
    cudaFree(d_output);
    delete[] image;
    delete[] output;
    delete[] mask;

    return 0;
}
