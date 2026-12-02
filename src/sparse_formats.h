#pragma once

#include <vector>

// formaty macierzy rzadkich po stronie CPU, wszystkie jako SoA

// COO: jedna trojka (row, col, val) na kazde niezero, posortowane po wierszach
struct CooMatrix {
    int rows = 0;
    int cols = 0;
    std::vector<int> row;
    std::vector<int> col;
    std::vector<float> val;

    int nnz() const {return static_cast<int>(val.size());}
};

// CSR: jak COO tylko tablice row zastepuje row_ptr
// niezera wiersza i leza na pozycjach od row_ptr[i] do row_ptr[i+1]-1
struct CsrMatrix {
    int rows = 0;
    int cols = 0;
    std::vector<int> row_ptr;
    std::vector<int> col;
    std::vector<float> val;

    int nnz() const {return static_cast<int>(val.size());}
};

// CSC: to samo co CSR tylko kolumnami
// niezera kolumny c leza na pozycjach od col_ptr[c] do col_ptr[c+1]-1
struct CscMatrix {
    int rows = 0;
    int cols = 0;
    std::vector<int> col_ptr;
    std::vector<int> row;
    std::vector<float> val;

    int nnz() const {return static_cast<int>(val.size());}
};

// konwersje formatow
CsrMatrix cooToCsr(const CooMatrix& coo);
CscMatrix cooToCsc(const CooMatrix& coo);
