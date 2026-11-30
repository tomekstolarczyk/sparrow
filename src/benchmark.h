#pragma once

#include <vector>

#include "sparse_formats.h"

// Time on the CPU clock in milliseconds
double cpuTimeMs();

// For one matrix: converts COO to CSR and CSC, computes the CPU reference, copies
// everything to the GPU, checks every SpMV kernel against the CPU (this run is also
// the warm-up), then measures every kernel and prints times and metrics.
// Returns false if some kernel gave a wrong result.
bool benchmarkSpmv(const CooMatrix& coo, const std::vector<float>& x);
