#include "sparse_formats.h"

// Turns per-row (or per-column) counts into start positions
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

// COO -> CSR. Since COO is sorted by row, col and val are already in CSR order
// and can be copied as they are. 
CsrMatrix cooToCsr(const CooMatrix& coo)
{
    CsrMatrix csr;
    csr.rows = coo.rows;
    csr.cols = coo.cols;
    csr.col = coo.col;
    csr.val = coo.val;

    // 1. count nonzeros in every row
    std::vector<int> count(coo.rows, 0);
    for (int e = 0; e < coo.nnz(); e++)
    {
        count[coo.row[e]]++;
    }

    // 2. row i+1 starts where row i starts plus the length of row i
    csr.row_ptr = countsToPointers(count);

    return csr;
}

// COO -> CSC. COO is sorted by row, not by column, so elements have to be moved
CscMatrix cooToCsc(const CooMatrix& coo)
{
    CscMatrix csc;
    csc.rows = coo.rows;
    csc.cols = coo.cols;

    // 1. count nonzeros in every column
    std::vector<int> count(coo.cols, 0);
    for (int e = 0; e < coo.nnz(); e++)
    {
        count[coo.col[e]]++;
    }

    // 2. column c+1 starts where column c starts plus the length of column c
    csc.col_ptr = countsToPointers(count);

    // 3. put every element into its column.
    csc.row.resize(coo.nnz());
    csc.val.resize(coo.nnz());
    std::vector<int> placed(coo.cols, 0); // how many elements of column c are already in place

    for (int e = 0; e < coo.nnz(); e++)
    {
        int c = coo.col[e];
        // position = start of the column + number of elements already placed there
        int pos = csc.col_ptr[c] + placed[c];
        csc.row[pos] = coo.row[e];
        csc.val[pos] = coo.val[e];
        placed[c]++;
    }

    return csc;
}
