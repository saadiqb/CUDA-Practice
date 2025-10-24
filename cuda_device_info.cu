#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <string.h>
#include <stdio.h>

int main()
{
    char name[] = "";
    int dvCount = 0;
    cudaError_t cudaStatus;
    cudaStatus  = cudaGetDeviceCount(&dvCount);
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "cudaGetDeviceCount has failed: %s\n", cudaGetErrorName(cudaStatus));
        return 1;
    }
    
    if (dvCount == 0) {
        printf("NO CUDA Devices found. \n");
        return 1;
    }

    for (int d = 0; d < dvCount; d++) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, d);

        printf("Device %d:\n", d);
        printf("  Name:              %s\n", prop.name);
        printf("  Clock Rate (MHz):  %.2f\n", prop.clockRate * 1.0e-3);
        printf("  Compute Capability: %d.%d\n", prop.major, prop.minor);
        printf("  Streaming Multiprocessors: %d\n", prop.multiProcessorCount);
        printf("  Cores per SM:       %d\n", prop.regsPerBlock / prop.warpSize);
        printf("  Warp Size:          %d\n", prop.warpSize);
        printf("  Global Memory (MB): %.2f\n", prop.totalGlobalMem * 1.0e-6);
        printf("  Constant Memory (KB): %d\n", prop.totalConstMem * 1.0e-3);
        printf("  Shared Memory per Block (KB): %d\n", prop.sharedMemPerBlock / 1024);
        printf("  Registers per Block:  %d\n", prop.regsPerBlock);
        printf("  Max Threads per Block: %d\n", prop.maxThreadsPerBlock);
        printf("  Max Block Size (x,y,z): (%d, %d, %d)\n", prop.maxThreadsPerBlock, prop.maxThreadsPerBlock, 1);
        printf("  Max Grid Size (x,y,z): (%d, %d, %d)\n", prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
        printf("\n");

       // printf("Device %d --> Property 1 is %d, Property 2 is %d\n", d, dp.maxThreadsPerMultiProcessor, dp.warpSize);
       // strcpy(name, dp.name);
       // printf("GPU Name: %s\n", name);
    }

    return 0;
}
