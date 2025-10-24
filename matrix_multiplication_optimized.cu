
#include "cuda_runtime.h"
#include <cuda.h>
#include "device_launch_parameters.h"
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <iostream>
#include <iomanip>

// CUDA kernel for matrix multiplication
__global__ void matrixMul(float* P, const float* M, const float* N, int size) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < size && col < size) {
        float sum = 0.0f;
        for (int i = 0; i < size; i++) {
            sum += M[row * size + i] * N[i * size + col];
        }
        P[row * size + col] = sum;
    }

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

void matrixMul2(float* P, const float* M, const float* N, int size, int blockW) {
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

    int blockWidth = blockW;
    int numBlocks = size / blockWidth;
    if (size % blockWidth) numBlocks++;

    dim3 blocksPerGrid(numBlocks, numBlocks);
    dim3 threadsPerBlock(blockWidth, blockWidth);

    float timeOnDevice = 0;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    // Call Matrix multiplication kernel
    matrixMul <<<blocksPerGrid, threadsPerBlock>>>(d_P, d_M, d_N, size);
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
    
    // block widths
    const int blockWidths[] = { 2, 5, 10, 25, 32 };
    const int num_blocks = sizeof(blockWidths) / sizeof(blockWidths[0]);
    
    // matrices equivalence tolerance
    const float tolerance = (float)1E-4;

    for (int i = 0; i < num_sizes; ++i) {
        for (int j = 0; j < num_blocks; j++) {
            int block = blockWidths[j];
            int size = sizes[i];
            std::cout << std::endl;
            std::cout << "       MATRIX SIZE =  " << sizes[i] << "      BLOCK WIDTH =    " << block << std::endl;
            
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

            matrixMul2(P, M, N, size, block);
            compareMatrices(P, M, N, size, tolerance);

            // Free host memory
            free(M);
            free(N);
            free(P);
            //delete[] h_P_cpu;
        }

       
    }
    return 0;
}
