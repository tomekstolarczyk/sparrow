#pragma once

#include <cstddef>

#include <cuda_runtime.h>
#include <cusparse.h>

// Error handling for CUDA calls: after every GPU operation check its status, 
// and on an error free the GPU memory and print a message.

// Every cudaMalloc in the program goes through deviceAlloc, which remembers the pointer.
void* deviceAlloc(size_t bytes);
// Frees everything allocated by deviceAlloc (and destroys the cuSPARSE handle, if there is one).
// Returns false if some cudaFree failed.
bool freeAllDevice();

// The cuSPARSE handle (the library's state, passed to every cuSPARSE call).
// Created on the first use, destroyed by freeAllDevice, so it is also released on an error.
cusparseHandle_t cusparseHandle();

// Prints which CUDA call failed and where, frees the GPU memory and ends the program.
void cudaFail(cudaError_t err, const char* call, const char* file, int line);

// Same as cudaFail, for cuSPARSE calls (they return cusparseStatus_t, not cudaError_t).
void cusparseFail(cusparseStatus_t status, const char* call, const char* file, int line);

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

// Wrap every cuSPARSE call: CUSPARSE_CHECK(cusparseSpMV(...));
#define CUSPARSE_CHECK(call)                                   \
    do                                                         \
    {                                                          \
        cusparseStatus_t status_ = (call);                     \
        if (status_ != CUSPARSE_STATUS_SUCCESS)                \
        {                                                      \
            cusparseFail(status_, #call, __FILE__, __LINE__);  \
        }                                                      \
    } while (0)
