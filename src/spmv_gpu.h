#pragma once

#include <vector>

#include "sparse_formats.h"

// y = A x on the GPU with the COO kernel (one thread per nonzero, atomicAdd)
void spmvCooGpu(const CooMatrix& coo, const std::vector<float>& x, std::vector<float>& y);

// y = A x on the GPU with the CSR scalar kernel (one thread per row)
void spmvCsrScalarGpu(const CsrMatrix& csr, const std::vector<float>& x, std::vector<float>& y);

// y = A x on the GPU with the CSR vector kernel (one warp per row, warp shuffle)
void spmvCsrVectorGpu(const CsrMatrix& csr, const std::vector<float>& x, std::vector<float>& y);

// y = A x on the GPU with the CSC kernel (one thread per column, atomicAdd)
void spmvCscGpu(const CscMatrix& csc, const std::vector<float>& x, std::vector<float>& y);
