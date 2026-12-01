#pragma once

#include "gpu_transfer.h"

// C = A B on the GPU, A and B sparse in the same format, C dense and row-major
// (C[i][j] at c[i * B.cols + j]).

// A, B and C are already in GPU memory (C allocated for A.rows * B.cols floats).

// Like in spmv_gpu.h, these functions only zero C and start the kernel,
// the caller synchronizes.

// The same four variants as in SpMV, but every unit of work now carries a whole sparse row
// (or column) of the other matrix, so the "one thread" variants became "one warp".

// COO: one warp per nonzero a_ik of A
void spmmCoo(const DeviceCoo& d_a, const DeviceCoo& d_b, float* d_c);

// CSR scalar: one thread per row i of A (the CPU loops in a kernel)
void spmmCsrScalar(const DeviceCsr& d_a, const DeviceCsr& d_b, float* d_c);

// CSR vector: one warp per row i of A, the 32 threads share the rows of B
void spmmCsrVector(const DeviceCsr& d_a, const DeviceCsr& d_b, float* d_c);

// CSC: one warp per nonzero b_kj of B
void spmmCsc(const DeviceCsc& d_a, const DeviceCsc& d_b, float* d_c);
