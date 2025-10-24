
#ifndef __CUDACC__  
    #define __CUDACC__
#endif

#include "cuda_runtime.h"
#include <cuda.h>
#include "device_launch_parameters.h"
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <iostream>
#include <iomanip>

#define TILE_WIDTH 25


// CUDA kernel for tiled matrix multiplication
__global__ void matrixMul(float* P, const float* M, const float* N, int size) {

    __shared__ float tileM[TILE_WIDTH][TILE_WIDTH];
    __shared__ float tileN[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x; 
    int by = blockIdx.y;
    int tx = threadIdx.x; 
    int ty = threadIdx.y;
    int bdy = blockDim.y;
    int bdx = blockDim.x;

    int row = by * bdy + ty;
    int col = bx * bdx + tx;
    float Pvalue = 0;

    for (int p = 0; p < size / TILE_WIDTH; p++) {
        tileM[ty][tx] = M[row * size + p * TILE_WIDTH + tx];
        tileN[ty][tx] = N[(p*TILE_WIDTH + ty)*size + col];
        __syncthreads();
        for (int i = 0; i < TILE_WIDTH; ++i) Pvalue += tileM[ty][i] * tileN[i][tx];
        __syncthreads();
    }
    P[row * size + col] = Pvalue;
}

// Matrix multiplication on Host (CPU)
void matrixMulHost(float* P, const float* M, const float* N, int size) {
    cudaEvent_t start, stop;
    float timeOnHost = 0;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (int row = 0; row < size; row++) {
        for (int col = 0; col < size; col++) {
            float sum = 0.0f;
            for (int i = 0; i < size; i++) {
                sum += M[row * size + i] * N[i * size + col];
            }
            P[row * size + col] = sum;
        }
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&timeOnHost, start, stop);
    // Measure time to do CPU computation
    printf("Time on Host (CPU) :  %f\n", timeOnHost);
}

void matrixMul2(float* P, const float* M, const float* N, int size) {
    float* d_M = 0;
    float* d_N = 0;
    float* d_P = 0;

    // Allocate device memory
    cudaError_t mallocError;
    mallocError = cudaMalloc((void**)&d_M, size * size * sizeof(float));
    if (mallocError != cudaSuccess) std::cout << "error allocating D_M" << std::endl;
    mallocError = cudaMalloc((void**)&d_N, size * size * sizeof(float));
    if (mallocError != cudaSuccess) std::cout << "error allocating D_N" << std::endl;
    mallocError = cudaMalloc((void**)&d_P, size * size * sizeof(float));
    if (mallocError != cudaSuccess) std::cout << "error allocating D_P" << std::endl;


    cudaEvent_t start, stop;

    // Copy input matrices from host to device
    cudaMemcpy(d_M, M, size * size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_N, N, size * size * sizeof(float), cudaMemcpyHostToDevice);

    cudaError_t mulError;

    int tileWidth = TILE_WIDTH;
    int numBlocks = size / tileWidth;
    if (size % tileWidth) numBlocks++;

    dim3 blocksPerGrid(numBlocks, numBlocks);
    dim3 threadsPerBlock(tileWidth, tileWidth);

    float timeOnDevice = 0;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    // Call Matrix multiplication kernel
    matrixMul << <blocksPerGrid, threadsPerBlock >> > (d_P, d_M, d_N, size);
    // Sometimes errors are thrown
    mulError = cudaGetLastError();
    if (mulError != cudaSuccess) {
        fprintf(stderr, "matrixMul Kernel error code; %s   ", cudaGetErrorString(mulError));
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&timeOnDevice, start, stop);
    // Measure time for computation on GPU
    std::cout << "Time on Device (GPU): " << timeOnDevice << std::endl;

    cudaDeviceSynchronize();

    // Transfer output matrix from device to host
    cudaError_t outErr;
    outErr = cudaMemcpy(P, d_P, size * size * sizeof(float), cudaMemcpyDeviceToHost);
    if (outErr != cudaSuccess) std::cout << "error copying output matrix from device to host" << std::endl;
    // release memory 
    cudaFree(d_M);
    cudaFree(d_N);
    cudaFree(d_P);
}

// Recording Transfer times to and from device (for part2 #1)
void matricesTransfer(float* M, float* N, float size) {
    float* d_M = 0;
    float* d_N = 0;

    // Allocate device memory
    cudaError_t mallocError;
    mallocError = cudaMalloc((void**)&d_M, size * size * sizeof(float));
    if (mallocError != cudaSuccess) std::cout << "error allocating D_M" << std::endl;
    mallocError = cudaMalloc((void**)&d_N, size * size * sizeof(float));
    if (mallocError != cudaSuccess) std::cout << "error allocating D_N" << std::endl;


    cudaEvent_t start, stop;
    float timeToDevice = 0;
    float timeToHost = 0;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Measure data transfer time from host to device
    cudaEventRecord(start);

    // Copy input matrices from host to device
    cudaMemcpy(d_M, M, size * size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_N, N, size * size * sizeof(float), cudaMemcpyHostToDevice);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&timeToDevice, start, stop);
    std::cout << "Time to copy host to device: " << timeToDevice << std::endl;


    // Measure data transfer time from device to host
    cudaEventRecord(start);

    // Copy input matrices from host to device
    cudaMemcpy(M, d_M, size * size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(N, d_N, size * size * sizeof(float), cudaMemcpyHostToDevice);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&timeToHost, start, stop);
    std::cout << "Time to copy device to host: " << timeToHost << std::endl;

    cudaFree(d_M);
    cudaFree(d_N);
}

// Function to check if two matrices are equal within some tolerance
void compareMatrices(const float* d_P, const float* M, const float* N, int size, float tolerance) {

    float* P = (float*)malloc(size * size * sizeof(float)); // store result of CPU computation

    bool flag = true;

    // run on CPU (Host) 
    matrixMulHost(P, M, N, size);

    for (int i = 0; i < size * size; i++)
    {
        if (d_P[i] - P[i] > tolerance)
        {
            flag = false;
            break;
        }
    }
    if (flag) {
        std::cout << "Test PASSED" << std::endl;
    }
    else {
        std::cout << "Test FAILED" << std::endl;
    }
}


int main(int argc, char* argv[])
{
    // matrices sizes
    const int sizes[] = { 100, 250, 500, 1000, 1500 };
    const int num_sizes = sizeof(sizes) / sizeof(sizes[0]);

    // matrices equivalence tolerance
    const float tolerance = (float)1E-6;

    cudaDeviceProp deviceProp;
    cudaFuncAttributes attr;
    cudaGetDeviceProperties(&deviceProp, 0);
    cudaFuncGetAttributes(&attr, matrixMul);

    printf("Registers: %d\n", attr.numRegs);
    printf("Shared Memory (Bytes): %d\n", attr.sharedSizeBytes);
    printf("Blocks per Streaming Multiprocessor: %d\n", 32); // turing ->T600
    printf("Maximum total threads simultaneously scheduled/executing: %d\n", attr.maxThreadsPerBlock * (TILE_WIDTH));

    for (int i = 0; i < num_sizes; ++i) {
        int tile = TILE_WIDTH;
            int size = sizes[i];
            std::cout << std::endl;
            std::cout << "       MATRIX SIZE =  " << sizes[i] << "      TILE WIDTH =    " << tile << std::endl;

            // Memory allocation for Host
            float* M = (float*)malloc(size * size * sizeof(float));
            float* N = (float*)malloc(size * size * sizeof(float));
            float* P = (float*)malloc(size * size * sizeof(float));

            // randomly initialize input matrices
            for (int k = 0; k < size * size; k++)
            {
                M[k] = (rand() / (float)RAND_MAX);
                N[k] = (rand() / (float)RAND_MAX);
            }

            /* RUN BELOW LINE TO BENCHMARK TRANSFER SPEEDS : Part 2 #1*/
            //matricesTransfer(M, N, size);

            matrixMul2(P, M, N, size);
            compareMatrices(P, M, N, size, tolerance);

            // Free host memory
            free(M);
            free(N);
            free(P);
            //delete[] h_P_cpu;
      

    }
    return 0;
}
