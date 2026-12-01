#pragma once

#include <cusparse.h>

#include "gpu_transfer.h"

// y = A x with cuSPARSE (cusparseSpMV), the library we compare our kernels with.
// cuSPARSE gets pointers to OUR arrays already on the GPU, without any copy: our SoA arrays
// (int indices from 0, float values, COO sorted by row) are exactly its COO, CSR and CSC formats.

// Everything cuSPARSE needs for one SpMV: descriptions of A, x and y, and its work buffer
struct CusparseSpmv
{
    cusparseSpMatDescr_t a = nullptr;
    cusparseDnVecDescr_t x = nullptr;
    cusparseDnVecDescr_t y = nullptr;
    void* buffer = nullptr;
};

// Setup, done once before the measurement: describe the arrays and allocate the work buffer
CusparseSpmv cusparseSpmvCoo(const DeviceCoo& d_coo, float* d_x, float* d_y);
CusparseSpmv cusparseSpmvCsr(const DeviceCsr& d_csr, float* d_x, float* d_y);
CusparseSpmv cusparseSpmvCsc(const DeviceCsc& d_csc, float* d_x, float* d_y);

// Starts y = A x (does not wait, like our kernels)
void cusparseSpmvRun(const CusparseSpmv& s);

// Destroys the descriptions (the buffer is freed with the rest by freeAllDevice)
void cusparseSpmvDestroy(CusparseSpmv& s);
