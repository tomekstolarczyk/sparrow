#include <cstdio>
#include <cstdlib>

#include "benchmark.h"
#include "matrix_generator.h"
#include "matrix_market_reader.h"
#include "sparse_formats.h"
#include "spmm_cpu.h"
#include "spmm_gpu.h"
#include "spmv_cpu.h"
#include "cuda_check.h"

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

// Copies C from the GPU (the blocking copy also waits for the kernel) and compares it with the CPU
static bool checkSpmm(const char* name, const float* d_c, size_t cSize,
                      const std::vector<float>& cCpu, const std::vector<float>& absSum)
{
    std::vector<float> cGpu;
    copyToHost(d_c, cSize, cGpu);
    printf("    %-12s", name);
    return compareResults(cGpu, cCpu, absSum, 1e-5f);
}

// SpMM on the GPU (all four variants) against the CPU, for random A (n x m) and B (m x p)
static bool testSpmmGpu(int n, int m, int p, float densityA, float densityB, unsigned seed)
{
    CooMatrix aCoo = generateRandom(n, m, densityA, seed);
    CooMatrix bCoo = generateRandom(m, p, densityB, seed + 1);
    CsrMatrix a = cooToCsr(aCoo);
    CsrMatrix b = cooToCsr(bCoo);
    printf("SpMM: A %d x %d (%.1f per row), B %d x %d (%.1f per row)\n",
           n, m, static_cast<double>(a.nnz()) / n, m, p, static_cast<double>(b.nnz()) / m);

    std::vector<float> cCpu;
    std::vector<float> absSum;
    spmmCpu(a, b, cCpu);
    spmmAbsSums(a, b, absSum);

    size_t cSize = static_cast<size_t>(n) * p;
    float* d_c = static_cast<float*>(deviceAlloc(cSize * sizeof(float)));
    bool ok = true;

    DeviceCoo d_aCoo = uploadCoo(aCoo);
    DeviceCoo d_bCoo = uploadCoo(bCoo);
    spmmCoo(d_aCoo, d_bCoo, d_c);
    ok = checkSpmm("COO", d_c, cSize, cCpu, absSum) && ok;

    DeviceCsr d_aCsr = uploadCsr(a);
    DeviceCsr d_bCsr = uploadCsr(b);
    spmmCsrScalar(d_aCsr, d_bCsr, d_c);
    ok = checkSpmm("CSR scalar", d_c, cSize, cCpu, absSum) && ok;
    spmmCsrVector(d_aCsr, d_bCsr, d_c);
    ok = checkSpmm("CSR vector", d_c, cSize, cCpu, absSum) && ok;

    DeviceCsc d_aCsc = uploadCsc(cooToCsc(aCoo));
    DeviceCsc d_bCsc = uploadCsc(cooToCsc(bCoo));
    spmmCsc(d_aCsc, d_bCsc, d_c);
    ok = checkSpmm("CSC", d_c, cSize, cCpu, absSum) && ok;

    freeAllDevice();
    return ok;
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

    // SpMM on the GPU: short rows of B (10 per row) and long rows (300 per row, > 32)
    allOk = testSpmmGpu(10000, 1000, 1000, 0.01f, 0.01f, 11) && allOk;
    allOk = testSpmmGpu(10000, 1000, 3000, 0.01f, 0.1f, 13) && allOk;
    // very sparse B (1 per row): many empty rows and columns of B
    allOk = testSpmmGpu(10000, 1000, 1000, 0.01f, 0.001f, 15) && allOk;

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
