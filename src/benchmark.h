#pragma once

#include <vector>

#include "sparse_formats.h"

// Which kernels to run: the "format" argument of the program (with cuSPARSE on the same format)
enum Format
{
    FORMAT_COO,
    FORMAT_CSR,
    FORMAT_CSC,
    FORMAT_ALL
};

// Time on the CPU clock in milliseconds
double cpuTimeMs();

// For one matrix: converts COO to CSR and CSC, computes the CPU reference, copies
// everything to the GPU, checks every SpMV kernel of the chosen format against the CPU (this run is also
// the warm-up), then measures every kernel and prints times and metrics.
// Returns false if some kernel gave a wrong result.
bool benchmarkSpmv(const CooMatrix& coo, const std::vector<float>& x, Format format);

// The same for C = A B (A, B sparse, C dense): converts A and B, computes the CPU reference,
// copies both matrices to the GPU in every format, checks and measures every SpMM kernel.
// A.cols must be equal to B.rows. Returns false if some kernel gave a wrong result.
bool benchmarkSpmm(const CooMatrix& a, const CooMatrix& b, Format format);
