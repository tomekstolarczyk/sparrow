#include <cstdio>
#include <cstdlib>

#include "benchmark.h"
#include "matrix_generator.h"
#include "matrix_market_reader.h"
#include "sparse_formats.h"
#include "spmm_cpu.h"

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

// SpMM on the CPU 
static bool testSpmmCpu()
{
    CooMatrix a;
    a.rows = 3;
    a.cols = 3;
    a.row = {0, 0, 1, 2};
    a.col = {0, 2, 1, 0};
    a.val = {1, 2, 3, 4};

    CooMatrix b;
    b.rows = 3;
    b.cols = 4;
    b.row = {0, 0, 1, 1, 2};
    b.col = {0, 3, 1, 2, 2};
    b.val = {5, 6, 7, 8, 9};

    std::vector<float> c;
    spmmCpu(cooToCsr(a), cooToCsr(b), c);

    std::vector<float> expected = {5, 0, 18, 6,
                                   0, 21, 24, 0,
                                   20, 0, 0, 24};

    printf("SpMM CPU, 3x3 times 3x4:\n");
    for (int i = 0; i < a.rows; i++)
    {
        for (int j = 0; j < b.cols; j++)
        {
            printf(" %4.0f", c[static_cast<size_t>(i) * b.cols + j]);
        }
        printf("\n");
    }

    // small integers are exact in float, so == is fine here
    if (c != expected)
    {
        printf("  WRONG: different from the result computed by hand\n\n");
        return false;
    }
    printf("  OK\n\n");
    return true;
}

// SpMM with random A (n x m) and B (m x p): generates them (measuring the time), then
// checks and measures all SpMM kernels
static bool benchmarkSpmmRandom(int n, int m, int p, float densityA, float densityB, unsigned seed)
{
    double start = cpuTimeMs();
    CooMatrix a = generateRandom(n, m, densityA, seed);
    CooMatrix b = generateRandom(m, p, densityB, seed + 1);
    double generateMs = cpuTimeMs() - start;

    printf("SpMM random: A %d x %d (%.1f per row, nnz = %d), B %d x %d (%.1f per row, nnz = %d), "
           "generated in %.1f ms\n",
           n, m, static_cast<double>(a.nnz()) / n, a.nnz(),
           m, p, static_cast<double>(b.nnz()) / m, b.nnz(), generateMs);
    return benchmarkSpmm(a, b);
}

// SpMM with banded A (n x n) and B (n x p), both with the same half-width
static bool benchmarkSpmmBanded(int n, int p, int halfWidth, unsigned seed)
{
    double start = cpuTimeMs();
    CooMatrix a = generateBanded(n, n, halfWidth, seed);
    CooMatrix b = generateBanded(n, p, halfWidth, seed + 1);
    double generateMs = cpuTimeMs() - start;

    printf("SpMM banded: A %d x %d, B %d x %d, half-width %d (nnz A = %d, B = %d), generated in %.1f ms\n",
           n, n, n, p, halfWidth, a.nnz(), b.nnz(), generateMs);
    return benchmarkSpmm(a, b);
}

// Random matrix: generates it (measuring the time), then checks and measures all kernels
static bool benchmarkRandom(int rows, int cols, float density, unsigned seed)
{
    double start = cpuTimeMs();
    CooMatrix coo = generateRandom(rows, cols, density, seed);
    double generateMs = cpuTimeMs() - start;

    printf("random %d x %d, density %g: nnz = %d, %.1f per row, generated in %.1f ms\n",
           rows, cols, density, coo.nnz(), static_cast<double>(coo.nnz()) / rows, generateMs);
    return benchmarkSpmv(coo, generateVector(cols, seed + 1));
}

// Banded matrix: generates it (measuring the time), then checks and measures all kernels
static bool benchmarkBanded(int rows, int cols, int halfWidth, unsigned seed)
{
    double start = cpuTimeMs();
    CooMatrix coo = generateBanded(rows, cols, halfWidth, seed);
    double generateMs = cpuTimeMs() - start;

    printf("banded %d x %d, half-width %d: nnz = %d, generated in %.1f ms\n",
           rows, cols, halfWidth, coo.nnz(), generateMs);
    return benchmarkSpmv(coo, generateVector(cols, seed + 1));
}

// checks and measurements of all SpMV kernels
int main(int argc, char** argv)
{
    // with a file name: only that file, with a random x
    if (argc > 1)
    {
        CooMatrix coo;
        double start = cpuTimeMs();
        if (!readMatrixMarket(argv[1], coo))
        {
            return EXIT_FAILURE;
        }
        printf("%s: %d x %d, nnz = %d, read in %.1f ms\n",
               argv[1], coo.rows, coo.cols, coo.nnz(), cpuTimeMs() - start);
        if (!benchmarkSpmv(coo, generateVector(coo.cols, 7)))
        {
            return EXIT_FAILURE;
        }
        return EXIT_SUCCESS;
    }

    bool allOk = true;

    // 0. SpMM on the CPU, example computed by hand
    allOk = testSpmmCpu() && allOk;

    // 1. small example with a known result: x = (1, 2, 3, 4) gives y = (-11, 6, 9.5, 0, 18)
    CooMatrix example;
    if (!readMatrixMarket("data/example.mtx", example))
    {
        return EXIT_FAILURE;
    }
    printDense(example);
    std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
    printf("data/example.mtx\n");
    allOk = benchmarkSpmv(example, x) && allOk;

    // 2. random: short rows (10 per row, fits in L2) and long rows (300 per row, 30M nonzeros)
    allOk = benchmarkRandom(100000, 100000, 0.0001f, 1) && allOk;
    allOk = benchmarkRandom(100000, 100000, 0.003f, 3) && allOk;

    // 3. banded: narrow band (3 per row) and wide band (65 per row, 32M nonzeros)
    allOk = benchmarkBanded(1000000, 1000000, 1, 5) && allOk;
    allOk = benchmarkBanded(500000, 500000, 32, 7) && allOk;

    // 4. SpMM, small checks first: short rows of B (10), long rows (300, > 32),
    //    very sparse B (1 per row: many empty rows and columns)
    allOk = benchmarkSpmmRandom(10000, 1000, 1000, 0.01f, 0.01f, 11) && allOk;
    allOk = benchmarkSpmmRandom(10000, 1000, 3000, 0.01f, 0.1f, 13) && allOk;
    allOk = benchmarkSpmmRandom(10000, 1000, 1000, 0.01f, 0.001f, 15) && allOk;

    // 5. SpMM at the size from the task: A with 1M nonzeros, B 1000 x 1000
    allOk = benchmarkSpmmRandom(100000, 1000, 1000, 0.01f, 0.01f, 17) && allOk;
    allOk = benchmarkSpmmRandom(100000, 1000, 1000, 0.01f, 0.1f, 19) && allOk;
    allOk = benchmarkSpmmBanded(10000, 10000, 8, 21) && allOk;

    if (allOk)
    {
        printf("all tests passed\n");
        return EXIT_SUCCESS;
    }
    printf("SOME TESTS FAILED\n");
    return EXIT_FAILURE;
}
