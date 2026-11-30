#pragma once

#include "gpu_transfer.h"

// y = A x on the GPU. 

// A, x and y are already in GPU memory (copied once, outside).

// These functions only start the kernel and do not wait for it to finish:
// the caller synchronizes (cudaDeviceSynchronize, cudaEventSynchronize or a cudaMemcpy).

// COO: one thread per nonzero, atomicAdd
void spmvCoo(const DeviceCoo& d_coo, const float* d_x, float* d_y);

// CSR scalar: one thread per row
void spmvCsrScalar(const DeviceCsr& d_csr, const float* d_x, float* d_y);

// CSR vector: one warp per row, warp shuffle
void spmvCsrVector(const DeviceCsr& d_csr, const float* d_x, float* d_y);

// CSC: one thread per column, atomicAdd
void spmvCsc(const DeviceCsc& d_csc, const float* d_x, float* d_y);
