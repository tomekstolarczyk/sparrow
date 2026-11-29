#pragma once

#include <cstddef>

#include <cuda_runtime.h>

// Error handling for CUDA calls: after every GPU operation check its status, 
// and on an error free the GPU memory and print a message.

// Every cudaMalloc in the program goes through deviceAlloc, which remembers the pointer.
void* deviceAlloc(size_t bytes);
// Frees everything allocated by deviceAlloc. Returns false if some cudaFree failed.
bool freeAllDevice();

// Prints which CUDA call failed and where, frees the GPU memory and ends the program.
void cudaFail(cudaError_t err, const char* call, const char* file, int line);

// Wrap every CUDA call: CUDA_CHECK(cudaMemcpy(...));
#define CUDA_CHECK(call)                                   \
    do                                                     \
    {                                                      \
        cudaError_t err_ = (call);                         \
        if (err_ != cudaSuccess)                           \
        {                                                  \
            cudaFail(err_, #call, __FILE__, __LINE__);     \
        }                                                  \
    } while (0)
