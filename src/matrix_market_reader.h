#pragma once

#include "sparse_formats.h"

// Reads a sparse matrix from a text file in Matrix Market coordinate format:
//   %%MatrixMarket matrix coordinate real general
//   % comment lines
//   rows cols nnz
//   i j value        (one line per nonzero, indices start from 1)
bool readMatrixMarket(const char* path, CooMatrix& coo);
