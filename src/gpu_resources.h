#pragma once

#include <cstddef>

#include <cuda_runtime.h>
#include <cusparse.h>

// obsluga zasobow GPU: 
// po kazdej operacji na GPU sprawdzamy status, a przy bledzie wypisujemy komunikat,
// zwalniamy wszystkie zasoby i konczymy program

// kazdy cudaMalloc w programie idzie przez deviceAlloc, ktory zapamietuje wskaznik
void* deviceAlloc(size_t bytes);
// zwalnia wszystko z deviceAlloc, zwraca false jesli jakis cudaFree sie nie udal
bool freeAllDevice();

// uchwyt cuSPARSE
cusparseHandle_t cusparseHandle();

// wypisuje ktore wywolanie CUDA sie wywalilo i gdzie, zwalnia pamiec GPU i konczy program
void cudaFail(cudaError_t err, const char* call, const char* file, int line);
// to samo dla cuSPARSE 
void cusparseFail(cusparseStatus_t status, const char* call, const char* file, int line);

// kazde wywolanie CUDA owijamy: CUDA_CHECK(cudaMemcpy(...));
#define CUDA_CHECK(call)                                   \
    do                                                     \
    {                                                      \
        cudaError_t err_ = (call);                         \
        if (err_ != cudaSuccess)                           \
        {                                                  \
            cudaFail(err_, #call, __FILE__, __LINE__);     \
        }                                                  \
    } while (0)

// kazde wywolanie cuSPARSE owijamy: CUSPARSE_CHECK(cusparseSpMV(...));
#define CUSPARSE_CHECK(call)                                   \
    do                                                         \
    {                                                          \
        cusparseStatus_t status_ = (call);                     \
        if (status_ != CUSPARSE_STATUS_SUCCESS)                \
        {                                                      \
            cusparseFail(status_, #call, __FILE__, __LINE__);  \
        }                                                      \
    } while (0)
