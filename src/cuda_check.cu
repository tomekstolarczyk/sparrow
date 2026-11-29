#include "cuda_check.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

// all GPU memory allocated so far and not freed yet
static std::vector<void*> deviceAllocations;

void* deviceAlloc(size_t bytes)
{
    void* ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&ptr, bytes));
    deviceAllocations.push_back(ptr);
    return ptr;
}

bool freeAllDevice()
{
    bool allFreed = true;
    for (size_t k = 0; k < deviceAllocations.size(); k++)
    {
        cudaError_t err = cudaFree(deviceAllocations[k]);
        if (err != cudaSuccess)
        {
            fprintf(stderr, "cudaFree failed: %s\n", cudaGetErrorString(err));
            allFreed = false;
        }
    }
    deviceAllocations.clear();
    return allFreed;
}

void cudaFail(cudaError_t err, const char* call, const char* file, int line)
{
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorName(err), file, line);
    fprintf(stderr, "  call:    %s\n", call);
    fprintf(stderr, "  message: %s\n", cudaGetErrorString(err));

    // after a serious error the GPU is left in a broken state and even cudaFree fails;
    // only then resetting the device is the way to release everything
    if (!freeAllDevice())
    {
        cudaDeviceReset();
    }

    exit(EXIT_FAILURE);
}
