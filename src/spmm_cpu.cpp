#include "spmm_cpu.h"

#include <cstddef>


// For every nonzero a_ik we take the whole row k of B; each nonzero b_kj 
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
