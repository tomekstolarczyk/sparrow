#include "spmv_cpu.h"

#include <cmath>
#include <cstdio>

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

bool compareResults(const std::vector<float>& yGpu, const std::vector<float>& yCpu,
                    const std::vector<float>& absSum, float tolerance)
{
    if (yGpu.size() != yCpu.size())
    {
        printf("  WRONG: GPU result has %zu rows, CPU result has %zu\n", yGpu.size(), yCpu.size());
        return false;
    }

    float largestError = 0.0f; // the largest |yGpu - yCpu| / absSum seen so far
    for (size_t i = 0; i < yCpu.size(); i++)
    {
        float difference = std::fabs(yGpu[i] - yCpu[i]);
        float allowed = tolerance * absSum[i];

        // NaN has to be checked on its own as every comparison with NaN is false
        if (std::isnan(yGpu[i]) || difference > allowed)
        {
            printf("  WRONG at row %zu: GPU = %g, CPU = %g (difference %g, allowed %g)\n",
                   i, yGpu[i], yCpu[i], difference, allowed);
            return false;
        }

        if (absSum[i] > 0.0f && difference / absSum[i] > largestError)
        {
            largestError = difference / absSum[i];
        }
    }

    printf("  OK, largest error = %.1e of sum |a*x|\n", largestError);
    return true;
}
