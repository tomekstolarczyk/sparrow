#pragma once

#include <vector>

#include "sparse_formats.h"

// Reference y = A x on the CPU, used to check the GPU results and to compare times.
void spmvCpu(const CsrMatrix& csr, const std::vector<float>& x, 
            std::vector<float>& y, std::vector<float>& absSum);

// Checks a GPU result against the CPU reference, row by row
bool compareResults(const std::vector<float>& yGpu, const std::vector<float>& yCpu,
                    const std::vector<float>& absSum, float tolerance);
