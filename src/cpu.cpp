#include "cpu.h"

#include <cmath>

// One row at a time
void spmvCpu(const CsrMatrix& csr, const std::vector<float>& x,
             std::vector<float>& y, std::vector<float>& absSum)
{
    y.resize(csr.rows);
    absSum.resize(csr.rows);

    for (int i = 0; i < csr.rows; i++)
    {
        float sum = 0.0f;
        float sumAbs = 0.0f;

        // nonzeros of row i are at positions row_ptr[i] .. row_ptr[i+1]-1
        for (int e = csr.row_ptr[i]; e < csr.row_ptr[i + 1]; e++)
        {
            float product = csr.val[e] * x[csr.col[e]];
            sum += product;
            sumAbs += std::fabs(product);
        }

        y[i] = sum;
        absSum[i] = sumAbs;
    }
}
