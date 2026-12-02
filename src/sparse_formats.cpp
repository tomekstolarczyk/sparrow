#include "sparse_formats.h"

// zamienia liczbe niezer w kazdym wierszu (albo kolumnie) na pozycje gdzie ten wiersz sie zaczyna
static std::vector<int> countsToPointers(const std::vector<int>& count)
{
    int n = static_cast<int>(count.size());
    std::vector<int> ptr(n + 1);
    ptr[0] = 0;

    for (int i = 0; i < n; i++)
    {
        ptr[i + 1] = ptr[i] + count[i];
    }

    return ptr;
}

// COO -> CSR. COO jest posortowane po wierszach wiec col i val sa juz w kolejnosci CSR
CsrMatrix cooToCsr(const CooMatrix& coo)
{
    CsrMatrix csr;
    csr.rows = coo.rows;
    csr.cols = coo.cols;
    csr.col = coo.col;
    csr.val = coo.val;

    // 1. liczymy niezera w kazdym wierszu
    std::vector<int> count(coo.rows, 0);
    for (int e = 0; e < coo.nnz(); e++)
    {
        count[coo.row[e]]++;
    }

    // 2. wiersz i+1 zaczyna sie tam gdzie wiersz i plus dlugosc wiersza i
    csr.row_ptr = countsToPointers(count);

    return csr;
}

// COO -> CSC. COO jest posortowane po wierszach a nie po kolumnach wiec elementy trzeba poprzestawiac
CscMatrix cooToCsc(const CooMatrix& coo)
{
    CscMatrix csc;
    csc.rows = coo.rows;
    csc.cols = coo.cols;

    // 1. liczymy niezera w kazdej kolumnie
    std::vector<int> count(coo.cols, 0);
    for (int e = 0; e < coo.nnz(); e++)
    {
        count[coo.col[e]]++;
    }

    // 2. kolumna c+1 zaczyna sie tam gdzie kolumna c plus dlugosc kolumny c
    csc.col_ptr = countsToPointers(count);

    // 3. wkladamy kazdy element do jego kolumny
    csc.row.resize(coo.nnz());
    csc.val.resize(coo.nnz());
    std::vector<int> placed(coo.cols, 0); // ile elementow kolumny c juz wlozylismy

    for (int e = 0; e < coo.nnz(); e++)
    {
        int c = coo.col[e];
        // pozycja = poczatek kolumny + ile elementow juz tam lezy
        int pos = csc.col_ptr[c] + placed[c];
        csc.row[pos] = coo.row[e];
        csc.val[pos] = coo.val[e];
        placed[c]++;
    }

    return csc;
}
