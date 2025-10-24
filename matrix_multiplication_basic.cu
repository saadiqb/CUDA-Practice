#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// CUDA kernel for matrix multiplication
__global__ void matrixMul(float *P, const float *M, const float *N, int size) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += M[row * size + i] * N[i * size + col];
    }
    P[row * size + col] = sum;
}

// Host function to perform matrix multiplication on GPU
void matrixMulHost(float *P, float *M, float *N, int size) {
    float *d_M, *d_N, *d_P;

    // Allocate device memory
    cudaMalloc((void **)&d_M, size * size * sizeof(float));
    cudaMalloc((void **)&d_N, size * size * sizeof(float));
    cudaMalloc((void **)&d_P, size * size * sizeof(float));

    // Transfer input matrices from host to device
    cudaMemcpy(d_M, M, size * size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_N, N, size * size * sizeof(float), cudaMemcpyHostToDevice);

    // Define block and grid dimensions
    dim3 blockSize(32, 32);
    dim3 gridSize((size + blockSize.x - 1) / blockSize.x, (size + blockSize.y - 1) / blockSize.y);

    // Launch the matrix multiplication kernel
    matrixMul<<<gridSize, blockSize>>>(d_P, d_M, d_N, size);

    // Transfer output matrix from device to host
    cudaMemcpy(P, d_P, size * size * sizeof(float), cudaMemcpyDeviceToHost);

    // Free device memory
    cudaFree(d_M);
    cudaFree(d_N);
    cudaFree(d_P);
}

int main() {
    const int sizes[] = {100, 250, 500, 1000, 1500};
    const int num_sizes = sizeof(sizes) / sizeof(sizes[0]);

    for (int i = 0; i < num_sizes; ++i) {
        int size = sizes[i];
        float *M = (float *)malloc(size * size * sizeof(float));
        float *N = (float *)malloc(size * size * sizeof(float));
        float *P = (float *)malloc(size * size * sizeof(float));

        // Initialize matrices M and N with random values
        for (int j = 0; j < size * size; ++j) {
            M[j] = rand() / (float)RAND_MAX;
            N[j] = rand() / (float)RAND_MAX;
        }

        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        // Measure data transfer time from host to device
        cudaEventRecord(start);
        matrixMulHost(P, M, N, size);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float transfer_time_host_to_device;
        cudaEventElapsedTime(&transfer_time_host_to_device, start, stop);

        // Measure data transfer time from device to host
        cudaEventRecord(start);
        cudaMemcpy(P, d_P, size * size * sizeof(float), cudaMemcpyDeviceToHost);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float transfer_time_device_to_host;
        cudaEventElapsedTime(&transfer_time_device_to_host, start, stop);

        printf("Matrix size: %d x %d\n", size, size);
        printf("Data transfer host to device time: %f ms\n", transfer_time_host_to_device);
        printf("Data transfer device to host time: %f ms\n", transfer_time_device_to_host);

        // Free host memory
        free(M);
        free(N);
        free(P);
    }

    return 0;
}
