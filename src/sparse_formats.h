#pragma once

#include <vector>

// Host-side sparse matrix formats. All of them are Structures of Arrays (SoA)

// Coordinate list: one (row, col, val) triple per nonzero, sorted by row.
struct CooMatrix {
    int rows = 0;
    int cols = 0;
    std::vector<int> row;
    std::vector<int> col;
    std::vector<float> val;

    int nnz() const {return static_cast<int>(val.size());}
};

// Compressed Sparse Row: like COO, but the row array is replaced by row_ptr.
// Nonzeros of row i are at positions row_ptr[i] .. row_ptr[i+1]-1
struct CsrMatrix {
    int rows = 0;
    int cols = 0;
    std::vector<int> row_ptr;
    std::vector<int> col;
    std::vector<float> val;

    int nnz() const {return static_cast<int>(val.size());}
};

// Compressed Sparse Column: CSR of the transposed matrix, stored column by column.
// Nonzeros of column c are at positions col_ptr[c] .. col_ptr[c+1]-1
struct CscMatrix {
    int rows = 0;
    int cols = 0;
    std::vector<int> col_ptr;
    std::vector<int> row;
    std::vector<float> val;

    int nnz() const {return static_cast<int>(val.size());}
};

// Format conversions (the input COO must be sorted by row)
CsrMatrix cooToCsr(const CooMatrix& coo);
CscMatrix cooToCsc(const CooMatrix& coo);
