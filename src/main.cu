#include <cstdio>
#include <cstdlib>

#include "matrix_generator.h"
#include "matrix_market_reader.h"
#include "sparse_formats.h"
#include "spmv_cpu.h"
#include "spmv_gpu.h"

// the project assumes 4-byte int indices and 4-byte float values (see docs)
static_assert(sizeof(int) == 4 && sizeof(float) == 4, "expected 4-byte int and float");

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

// relative tolerance of the GPU vs CPU comparison 
static const float TOLERANCE = 1e-5f;

// y = A x on the CPU and on the GPU for one matrix, then compares the results
static bool testSpmv(const char* name, const CooMatrix& coo, const std::vector<float>& x)
{
    printf("%s: %d x %d, nnz = %d\n", name, coo.rows, coo.cols, coo.nnz());

    CsrMatrix csr = cooToCsr(coo);
    CscMatrix csc = cooToCsc(coo);

    std::vector<float> yCpu;
    std::vector<float> absSum;
    spmvCpu(csr, x, yCpu, absSum);

    bool ok = true;
    std::vector<float> yGpu;

    printf("  %-12s", "COO");
    spmvCooGpu(coo, x, yGpu);
    ok = compareResults(yGpu, yCpu, absSum, TOLERANCE) && ok;

    printf("  %-12s", "CSR scalar");
    spmvCsrScalarGpu(csr, x, yGpu);
    ok = compareResults(yGpu, yCpu, absSum, TOLERANCE) && ok;

    printf("  %-12s", "CSR vector");
    spmvCsrVectorGpu(csr, x, yGpu);
    ok = compareResults(yGpu, yCpu, absSum, TOLERANCE) && ok;

    printf("  %-12s", "CSC");
    spmvCscGpu(csc, x, yGpu);
    ok = compareResults(yGpu, yCpu, absSum, TOLERANCE) && ok;

    return ok;
}

// temporary: tests of all SpMV kernels against the CPU
int main(int argc, char** argv)
{
    // with a file name: test only that file, with a random x
    if (argc > 1)
    {
        CooMatrix coo;
        if (!readMatrixMarket(argv[1], coo))
        {
            return EXIT_FAILURE;
        }
        if (!testSpmv(argv[1], coo, generateVector(coo.cols, 7)))
        {
            return EXIT_FAILURE;
        }
        return EXIT_SUCCESS;
    }

    bool allOk = true;

    // 1. small example with a known result: x = (1, 2, 3, 4) gives y = (-11, 6, 9.5, 0, 18)
    CooMatrix example;
    if (!readMatrixMarket("data/example.mtx", example))
    {
        return EXIT_FAILURE;
    }
    printDense(example);
    std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
    allOk = testSpmv("data/example.mtx", example, x) && allOk;

    // 2. random sparse matrices, at least 1M nonzeros: short rows (10 per row) and long rows (1000 per row)
    CooMatrix shortRows = generateRandom(100000, 100000, 0.0001f, 1);
    allOk = testSpmv("random, 10 per row", shortRows, generateVector(shortRows.cols, 2)) && allOk;
    CooMatrix longRows = generateRandom(2000, 100000, 0.01f, 3);
    allOk = testSpmv("random, 1000 per row", longRows, generateVector(longRows.cols, 4)) && allOk;

    // 3. banded sparse matrices: narrow band (3 per row) and wide band (65 per row)
    CooMatrix narrow = generateBanded(1000000, 1000000, 1, 5);
    allOk = testSpmv("banded, half-width 1", narrow, generateVector(narrow.cols, 6)) && allOk;
    CooMatrix wide = generateBanded(100000, 100000, 32, 7);
    allOk = testSpmv("banded, half-width 32", wide, generateVector(wide.cols, 8)) && allOk;

    if (allOk)
    {
        printf("all tests passed\n");
        return EXIT_SUCCESS;
    }
    printf("SOME TESTS FAILED\n");
    return EXIT_FAILURE;
}
