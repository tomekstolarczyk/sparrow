#pragma once

#include "gpu_transfer.h"

// C = A B on the GPU, A and B sparse in the same format, C dense and row-major
// (C[i][j] at c[i * B.cols + j]).

// A, B and C are already in GPU memory (C allocated for A.rows * B.cols floats).

// Like in spmv_gpu.h, these functions only zero C and start the kernel,
// the caller synchronizes.

// CSR: one warp per row i of A, the 32 threads share the rows of B
void spmmCsr(const DeviceCsr& d_a, const DeviceCsr& d_b, float* d_c);
