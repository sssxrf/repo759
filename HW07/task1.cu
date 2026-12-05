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

// Runs one tiled multiplication with element type T and prints the first and
// last elements of C, then the time in milliseconds.
//
// A and B hold random whole numbers in [-10, 10]. Using the same seed for every
// type gives every type the same matrices, and for these values float and
// double compute the products and sums exactly, so all three versions print the
// same C (a built-in correctness check).
template <typename T>
static void run(void (*matmul)(const T *, const T *, T *, unsigned int, unsigned int),
                unsigned int n, unsigned int block_dim, unsigned int seed) {
    const size_t size = static_cast<size_t>(n) * n;
    const size_t bytes = size * sizeof(T);

    T *A = new T[size];
    T *B = new T[size];
    T *C = new T[size];
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> dist(-10, 10);
    for (size_t i = 0; i < size; ++i) {
        A[i] = static_cast<T>(dist(gen));
        B[i] = static_cast<T>(dist(gen));
    }

    // Copy A and B to device memory; C is computed there.
    T *dA, *dB, *dC;
    check(cudaMalloc(&dA, bytes), "cudaMalloc(A)");
    check(cudaMalloc(&dB, bytes), "cudaMalloc(B)");
    check(cudaMalloc(&dC, bytes), "cudaMalloc(C)");
    check(cudaMemcpy(dA, A, bytes, cudaMemcpyHostToDevice), "copy A to device");
    check(cudaMemcpy(dB, B, bytes, cudaMemcpyHostToDevice), "copy B to device");

    // Warm-up call on a 1 x 1 matrix: it only writes C[0][0], which the real call
    // overwrites, and keeps the one-time kernel setup cost out of the timing.
    matmul(dA, dB, dC, 1, block_dim);
    check(cudaGetLastError(), "warm-up call");

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    matmul(dA, dB, dC, n, block_dim);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    check(cudaGetLastError(), "matmul");

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    check(cudaMemcpy(C, dC, bytes, cudaMemcpyDeviceToHost), "copy C to host");
    std::cout << C[0] << "\n";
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
}

int main(int argc, char *argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " n block_dim\n";
        return 1;
    }
    const unsigned int n = std::stoul(argv[1]);
    const unsigned int block_dim = std::stoul(argv[2]);
    // A block has block_dim * block_dim threads, and a block can have at most 1024.
    if (n == 0 || block_dim == 0 || block_dim > 32) {
        std::cerr << "n must be positive and block_dim must be in [1, 32].\n";
        return 1;
    }

    const unsigned int seed = std::random_device{}();
    run<int>(matmul_1, n, block_dim, seed);
    run<float>(matmul_2, n, block_dim, seed);
    run<double>(matmul_3, n, block_dim, seed);

    return 0;
}
