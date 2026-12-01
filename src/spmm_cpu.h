#pragma once

#include <vector>

#include "sparse_formats.h"

// Reference C = A B on the CPU, both A and B sparse (CSR), C dense and row-major
void spmmCpu(const CsrMatrix& a, const CsrMatrix& b, std::vector<float>& c);

// absSum[i * B.cols + j] = sum of |a_ik * b_kj| over k, the scale for the tolerance in compareResults
// (like rowAbsSums for SpMV). Computed once, outside the timed runs.
void spmmAbsSums(const CsrMatrix& a, const CsrMatrix& b, std::vector<float>& absSum);
