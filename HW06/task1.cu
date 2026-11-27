#include <cstdlib>
#include <iostream>
#include <random>
#include <string>

#include "matmul.cuh"

// Exits with a message if a CUDA call failed.
static void check(cudaError_t err, const char *what) {
    if (err != cudaSuccess) {
        std::cerr << what << " failed: " << cudaGetErrorString(err) << "\n";
        std::exit(1);
    }
}

int main(int argc, char *argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " n threads_per_block\n";
        return 1;
    }
    const size_t n = std::stoull(argv[1]);
    const unsigned int threads_per_block = std::stoul(argv[2]);
    if (n == 0 || threads_per_block == 0 || threads_per_block > 1024) {
        std::cerr << "n must be positive and threads_per_block must be in [1, 1024].\n";
        return 1;
    }
    const size_t size = n * n;
    const size_t bytes = size * sizeof(float);

    // n x n matrices A and B (row-major) with random floats in [-1, 1].
    float *A = new float[size];
    float *B = new float[size];
    float *C = new float[size];
    std::mt19937 gen(std::random_device{}());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < size; ++i) {
        A[i] = dist(gen);
        B[i] = dist(gen);
    }

    // Device copies of A and B, and space for C.
    float *dA, *dB, *dC;
    check(cudaMalloc(&dA, bytes), "cudaMalloc(A)");
    check(cudaMalloc(&dB, bytes), "cudaMalloc(B)");
    check(cudaMalloc(&dC, bytes), "cudaMalloc(C)");
    check(cudaMemcpy(dA, A, bytes, cudaMemcpyHostToDevice), "copy A to device");
    check(cudaMemcpy(dB, B, bytes, cudaMemcpyHostToDevice), "copy B to device");

    // Warm-up call on a 1 x 1 matrix: it only writes C[0][0], which the real call
    // overwrites, and keeps the one-time kernel setup cost out of the timing.
    matmul(dA, dB, dC, 1, threads_per_block);
    check(cudaDeviceSynchronize(), "warm-up call");

    // Time the matmul call with CUDA events.
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    matmul(dA, dB, dC, n, threads_per_block);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    check(cudaGetLastError(), "matmul");

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    // Copy C back; print its last element, then the time (ms).
    check(cudaMemcpy(C, dC, bytes, cudaMemcpyDeviceToHost), "copy C to host");
    std::cout << C[size - 1] << "\n";
    std::cout << ms << "\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    delete[] A;
    delete[] B;
    delete[] C;

    return 0;
}
