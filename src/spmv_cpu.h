#pragma once

#include <vector>

#include "sparse_formats.h"

// Reference y = A x on the CPU, used to check the GPU results and to compare times.
void spmvCpu(const CsrMatrix& csr, const std::vector<float>& x, std::vector<float>& y);

// absSum[i] = sum of |a_ij * x_j| in row i, the scale for the tolerance in compareResults.
// Computed once, outside the timed CPU runs, because the GPU kernels do not compute it either.
void rowAbsSums(const CsrMatrix& csr, const std::vector<float>& x, std::vector<float>& absSum);

// Checks a GPU result against the CPU reference, row by row
bool compareResults(const std::vector<float>& yGpu, const std::vector<float>& yCpu,
                    const std::vector<float>& absSum, float tolerance);
