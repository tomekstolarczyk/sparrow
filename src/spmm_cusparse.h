#pragma once

#include <cusparse.h>

#include "gpu_transfer.h"

// C = A B with cuSPARSE SpGEMM, the library we compare our SpMM with.
// Note: its result C is sparse (CSR), ours is dense. 

// Everything cuSPARSE SpGEMM needs, kept between runs so that the measured runs do not allocate
struct CusparseSpgemm
{
    cusparseSpMatDescr_t a = nullptr;
    cusparseSpMatDescr_t b = nullptr;
    int rows = 0;  // rows of C = rows of A
    int cols = 0;  // columns of C = columns of B

    // the result C in CSR, in GPU memory
    int* cRowPtr = nullptr;
    int* cCol = nullptr;
    float* cVal = nullptr;
    long long nnzC = 0;      // nonzeros of C after the last run
    long long capacity = 0;  // how many nonzeros cCol and cVal can hold

    // work buffers of the two passes
    void* buffer1 = nullptr;
    size_t buffer1Bytes = 0;
    void* buffer2 = nullptr;
    size_t buffer2Bytes = 0;
};

// Setup, done once before the measurement: describe A and B, allocate the row pointers of C
CusparseSpgemm cusparseSpgemmSetup(const DeviceCsr& d_a, const DeviceCsr& d_b);

// One whole C = A B: estimation, computation, copy into cRowPtr / cCol / cVal.
// The first run also allocates the buffers and C; later runs reuse them.
// Waits for the GPU once (it has to know nnz(C) before the copy).
void cusparseSpgemmRun(CusparseSpgemm& s);

// Destroys the descriptions (GPU memory is freed with the rest by freeAllDevice)
void cusparseSpgemmDestroy(CusparseSpgemm& s);
