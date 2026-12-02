#include "spmm_cpu.h"

#include <cmath>
#include <cstddef>


// wiersz i C = suma wierszy B wazonych niezerami wiersza i A:
// dla kazdego niezera a_ik bierzemy caly wiersz k macierzy B i dodajemy go razy a_ik do wiersza i C
void spmmCpu(const CsrMatrix& a, const CsrMatrix& b, std::vector<float>& c)
{
    int p = b.cols;

    // C zaczyna od zera bo petle nizej tylko do niego dodaja
    c.assign(static_cast<size_t>(a.rows) * p, 0.0f);

    for (int i = 0; i < a.rows; i++)
    {
        // niezera a_ik wiersza i macierzy A
        for (int e = a.row_ptr[i]; e < a.row_ptr[i + 1]; e++)
        {
            int k = a.col[e];
            float aik = a.val[e];

            // niezera b_kj wiersza k macierzy B
            for (int f = b.row_ptr[k]; f < b.row_ptr[k + 1]; f++)
            {
                int j = b.col[f];
                c[static_cast<size_t>(i) * p + j] += aik * b.val[f];
            }
        }
    }
}

// te same petle co spmmCpu tylko sumuje wartosci bezwzgledne iloczynow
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
    long long products = 0; // moze wyjsc poza zakres int
    for (int e = 0; e < a.nnz(); e++)
    {
        int k = a.col[e];
        products += b.row_ptr[k + 1] - b.row_ptr[k];
    }
    return products;
}
