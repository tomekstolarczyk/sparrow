#pragma once

#include <vector>

#include "sparse_formats.h"

// wzorcowe y = A x na CPU, do sprawdzania wynikow GPU i porownania czasow
void spmvCpu(const CsrMatrix& csr, const std::vector<float>& x, std::vector<float>& y);

// absSum[i] = suma |a_ij * x_j| w wierszu i, skala tolerancji w compareResults
void rowAbsSums(const CsrMatrix& csr, const std::vector<float>& x, std::vector<float>& absSum);

// porownuje wynik GPU z wynikiem CPU element po elemencie (y w SpMV, C w SpMM)
bool compareResults(const std::vector<float>& yGpu, const std::vector<float>& yCpu,
                    const std::vector<float>& absSum, float tolerance);
