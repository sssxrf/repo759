#include <cstdlib>
#include <iostream>
#include <random>
#include <string>

#include "reduce.cuh"

// Exits with a message if a CUDA call failed.
static void check(cudaError_t err, const char *what) {
    if (err != cudaSuccess) {
        std::cerr << what << " failed: " << cudaGetErrorString(err) << "\n";
        std::exit(1);
    }
}

int main(int argc, char *argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " N threads_per_block\n";
        return 1;
    }
    const unsigned int N = std::stoul(argv[1]);
    const unsigned int threads_per_block = std::stoul(argv[2]);
    if (N == 0 || threads_per_block == 0 || threads_per_block > 1024) {
        std::cerr << "N must be positive and threads_per_block must be in [1, 1024].\n";
        return 1;
    }
    const size_t bytes = static_cast<size_t>(N) * sizeof(float);

    // Host array of N random floats in [-1, 1].
    float *h_input = new float[N];
    std::mt19937 gen(std::random_device{}());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (unsigned int i = 0; i < N; ++i) {
        h_input[i] = dist(gen);
    }

    // Device input (copy of the host array) and output (one slot per block of the
    // first reduce_kernel call; each block sums 2 * threads_per_block elements).
    const unsigned int first_blocks = (N + 2 * threads_per_block - 1) / (2 * threads_per_block);
    float *d_input, *d_output;
    check(cudaMalloc(&d_input, bytes), "cudaMalloc(input)");
    check(cudaMalloc(&d_output, first_blocks * sizeof(float)), "cudaMalloc(output)");
    check(cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice), "copy input to device");

    // Warm-up: reduce two numbers in separate scratch arrays, so the one-time
    // kernel setup cost stays out of the timing and the real input is untouched.
    float *d_warm_in, *d_warm_out;
    check(cudaMalloc(&d_warm_in, 2 * sizeof(float)), "cudaMalloc(warm-up input)");
    check(cudaMalloc(&d_warm_out, sizeof(float)), "cudaMalloc(warm-up output)");
    check(cudaMemset(d_warm_in, 0, 2 * sizeof(float)), "clear warm-up input");
    reduce(&d_warm_in, &d_warm_out, 2, threads_per_block);
    check(cudaGetLastError(), "warm-up call");
    cudaFree(d_warm_in);
    cudaFree(d_warm_out);

    // Time the reduce call with CUDA events.
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    reduce(&d_input, &d_output, N, threads_per_block);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    check(cudaGetLastError(), "reduce");

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    // reduce leaves the sum in the first element of *input (d_input after the swaps).
    float sum = 0.0f;
    check(cudaMemcpy(&sum, d_input, sizeof(float), cudaMemcpyDeviceToHost), "copy sum to host");
    std::cout << sum << "\n";
    std::cout << ms << "\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_input);
    cudaFree(d_output);
    delete[] h_input;

    return 0;
}
