#pragma once

#include <vector>

#include "sparse_formats.h"

// y = A x on the GPU with the CSR scalar kernel (one thread per row)
void spmvCsrScalarGpu(const CsrMatrix& csr, const std::vector<float>& x, std::vector<float>& y);
