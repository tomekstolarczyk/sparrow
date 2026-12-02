#pragma once

#include <vector>

#include "sparse_formats.h"

// wzorcowe C = A B na CPU, A i B rzadkie (CSR), C geste i zapisane wierszami
void spmmCpu(const CsrMatrix& a, const CsrMatrix& b, std::vector<float>& c);

// absSum[i * B.cols + j] = suma |a_ik * b_kj| po k, skala tolerancji w compareResults
// (jak rowAbsSums w SpMV), liczona raz poza pomiarem
void spmmAbsSums(const CsrMatrix& a, const CsrMatrix& b, std::vector<float>& absSum);

// liczba iloczynow a_ik * b_kj czyli praca C = A B (kazdy to mnozenie i dodawanie)
long long spmmProducts(const CsrMatrix& a, const CsrMatrix& b);
