#include <cstdio>
#include <cstdlib>

#include "benchmark.h"
#include "matrix_generator.h"
#include "matrix_market_reader.h"
#include "sparse_formats.h"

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

    if (allOk)
    {
        printf("all tests passed\n");
        return EXIT_SUCCESS;
    }
    printf("SOME TESTS FAILED\n");
    return EXIT_FAILURE;
}
