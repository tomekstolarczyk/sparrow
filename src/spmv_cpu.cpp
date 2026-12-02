#include "spmv_cpu.h"

#include <cmath>
#include <cstdio>

void spmvCpu(const CsrMatrix& csr, const std::vector<float>& x, std::vector<float>& y)
{
    y.resize(csr.rows);

    for (int i = 0; i < csr.rows; i++)
    {
        float sum = 0.0f;

        // niezera wiersza i leza na pozycjach od row_ptr[i] do row_ptr[i+1]-1
        for (int e = csr.row_ptr[i]; e < csr.row_ptr[i + 1]; e++)
        {
            sum += csr.val[e] * x[csr.col[e]];
        }

        y[i] = sum;
    }
}

// ta sama petla co w spmvCpu tylko sumuje wartosci bezwzgledne iloczynow
void rowAbsSums(const CsrMatrix& csr, const std::vector<float>& x, std::vector<float>& absSum)
{
    absSum.resize(csr.rows);

    for (int i = 0; i < csr.rows; i++)
    {
        float sumAbs = 0.0f;
        for (int e = csr.row_ptr[i]; e < csr.row_ptr[i + 1]; e++)
        {
            sumAbs += std::fabs(csr.val[e] * x[csr.col[e]]);
        }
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

    float largestError = 0.0f; // najwiekszy dotad |yGpu - yCpu| / absSum
    for (size_t i = 0; i < yCpu.size(); i++)
    {
        float difference = std::fabs(yGpu[i] - yCpu[i]);
        float allowed = tolerance * absSum[i];

        // NaN sprawdzamy osobno bo kazde porownanie z NaN daje false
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

    printf("  OK, largest error = %.1e of sum |products|\n", largestError);
    return true;
}
