#include <cstdio>
#include <cstdlib>

#include "cpu.h"
#include "matrix.h"
#include "matrix_market.h"

// the project assumes 4-byte int indices and 4-byte float values (see docs)
static_assert(sizeof(int) == 4 && sizeof(float) == 4, "expected 4-byte int and float");

// check CUDA call outcome, if error then print what and where and end program
#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err_ = (call);                                         \
        if (err_ != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                \
                    cudaGetErrorName(err_), __FILE__, __LINE__,            \
                    cudaGetErrorString(err_));                             \
            exit(EXIT_FAILURE);                                            \
        }                                                                  \
    } while (0)

// print a small COO matrix as a grid 
static void printDense(const CooMatrix& coo)
{
    std::vector<float> dense(static_cast<size_t>(coo.rows) * coo.cols, 0.0f);
    for (int e = 0; e < coo.nnz(); e++)
    {
        dense[static_cast<size_t>(coo.row[e]) * coo.cols + coo.col[e]] = coo.val[e];
    }

    // printing
    for (int i = 0; i < coo.rows; i++)
    {
        for (int c = 0; c < coo.cols; c++)
        {
            float v = dense[static_cast<size_t>(i) * coo.cols + c];
            if (v == 0.0f)
            {
                printf("  .  ");
            }
            else
            {
                printf(" %.2f", v);
            }
                
        }
        printf("\n");
    }
    printf("nnz = %d\n\n", coo.nnz());
}

// temporary: read a Matrix Market file and show it
int main(int argc, char** argv)
{
    const char* path = (argc > 1) ? argv[1] : "data/example.mtx";

    CooMatrix coo;
    if (!readMatrixMarket(path, coo))
    {
        return EXIT_FAILURE;
    }

    printf("%s: %d x %d, nnz = %d\n", path, coo.rows, coo.cols, coo.nnz());
    if (coo.rows <= 20 && coo.cols <= 20)
    {
        printDense(coo);
    }
        
    // CSR made from the sorted COO
    CsrMatrix csr = cooToCsr(coo);
    printf("row_ptr (first rows):");
    for (int i = 0; i <= csr.rows && i < 10; i++)
    {
        printf(" %d", csr.row_ptr[i]);
    }
    printf("\n");

    // x = (1, 2, 3, ...), for data/example.mtx the result should be (-11, 6, 9.5, 0, 18)
    std::vector<float> x(csr.cols);
    for (int c = 0; c < csr.cols; c++)
    {
        x[c] = static_cast<float>(c + 1);
    }

    std::vector<float> y;
    std::vector<float> absSum;
    spmvCpu(csr, x, y, absSum);

    printf("y = A x (first rows):\n");
    for (int i = 0; i < csr.rows && i < 10; i++)
    {
        printf("  y[%d] = %g   (sum of |a*x| = %g)\n", i, y[i], absSum[i]);
    }

    return 0;
}
