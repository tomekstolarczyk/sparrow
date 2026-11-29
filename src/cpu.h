#pragma once

#include <vector>

#include "matrix.h"

// Reference y = A x on the CPU, used to check the GPU results and to compare times.
void spmvCpu(const CsrMatrix& csr, const std::vector<float>& x, 
            std::vector<float>& y, std::vector<float>& absSum);
