#pragma once

#include <vector>

#include "sparse_formats.h"

// Reference C = A B on the CPU, both A and B sparse (CSR), C dense and row-major
void spmmCpu(const CsrMatrix& a, const CsrMatrix& b, std::vector<float>& c);

// absSum[i * B.cols + j] = sum of |a_ik * b_kj| over k, the scale for the tolerance in compareResults
// (like rowAbsSums for SpMV). Computed once, outside the timed runs.
void spmmAbsSums(const CsrMatrix& a, const CsrMatrix& b, std::vector<float>& absSum);

// Number of products a_ik * b_kj, i.e. the work of C = A B (one multiply and one add each).
// For every nonzero a_ik it is the length of row k of B, so it is not a simple function of nnz.
long long spmmProducts(const CsrMatrix& a, const CsrMatrix& b);
