#include "spmm_cpu.h"

#include <cmath>
#include <cstddef>


// For every nonzero a_ik we take the whole row k of B 
void spmmCpu(const CsrMatrix& a, const CsrMatrix& b, std::vector<float>& c)
{
    int p = b.cols;

    // C starts from zero, because the loops below only add to it
    c.assign(static_cast<size_t>(a.rows) * p, 0.0f);

    for (int i = 0; i < a.rows; i++)
    {
        // nonzeros a_ik of row i of A
        for (int e = a.row_ptr[i]; e < a.row_ptr[i + 1]; e++)
        {
            int k = a.col[e];
            float aik = a.val[e];

            // nonzeros b_kj of row k of B
            for (int f = b.row_ptr[k]; f < b.row_ptr[k + 1]; f++)
            {
                int j = b.col[f];
                c[static_cast<size_t>(i) * p + j] += aik * b.val[f];
            }
        }
    }
}

// Same loops as spmmCpu, but sums the absolute values of the products
void spmmAbsSums(const CsrMatrix& a, const CsrMatrix& b, std::vector<float>& absSum)
{
    int p = b.cols;
    absSum.assign(static_cast<size_t>(a.rows) * p, 0.0f);

    for (int i = 0; i < a.rows; i++)
    {
        for (int e = a.row_ptr[i]; e < a.row_ptr[i + 1]; e++)
        {
            int k = a.col[e];
            float aik = a.val[e];
            for (int f = b.row_ptr[k]; f < b.row_ptr[k + 1]; f++)
            {
                absSum[static_cast<size_t>(i) * p + b.col[f]] += std::fabs(aik * b.val[f]);
            }
        }
    }
}

long long spmmProducts(const CsrMatrix& a, const CsrMatrix& b)
{
    long long products = 0; // can be larger than the int range
    for (int e = 0; e < a.nnz(); e++)
    {
        int k = a.col[e];
        products += b.row_ptr[k + 1] - b.row_ptr[k];
    }
    return products;
}
