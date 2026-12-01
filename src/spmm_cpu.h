#pragma once

#include <vector>

#include "sparse_formats.h"

// Reference C = A B on the CPU, both A and B sparse (CSR), C dense and row-major
void spmmCpu(const CsrMatrix& a, const CsrMatrix& b, std::vector<float>& c);
