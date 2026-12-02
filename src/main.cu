#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "benchmark.h"
#include "matrix_generator.h"
#include "matrix_market_reader.h"
#include "sparse_formats.h"

// the project assumes 4-byte int indices and 4-byte float values (see docs)
static_assert(sizeof(int) == 4 && sizeof(float) == 4, "expected 4-byte int and float");

// Limits of the host memory, so that too big data gives a message instead of a crash:
// 200M nonzeros take 2.4 GB in COO, and CSR and CSC come on top of it
static const double MAX_NNZ = 200e6;
// the dense C of SpMM is kept on the host 4 times (CPU result, tolerance scale,
// copy from the GPU, cuSPARSE result), so 250M floats (1 GB) need 4 GB
static const double MAX_C_ELEMENTS = 250e6;

static void printUsage()
{
    printf("Usage:\n"
           "  ./sparrow                                                    all tests\n"
           "  ./sparrow operation format matrix_type n m param p [paramB]  one run, generated matrices\n"
           "  ./sparrow operation format file A_file [B_file]              one run, matrices from files\n"
           "\n"
           "  operation    spmv (y = A x) or spmm (C = A B, A and B sparse, C dense)\n"
           "  format       coo, csr, csc or all\n"
           "  matrix_type  random: param = density, 0 < param <= 1\n"
           "               banded: param = half-width k >= 0 (nonzeros where |i - j| <= k)\n"
           "  n m          A is n x m\n"
           "  p            spmm: B is m x p, of the same type as A; spmv: not used, give 0\n"
           "  paramB       spmm only, optional: param of B (without it B has the same param as A)\n"
           "  file         Matrix Market files (coordinate, indices from 1), B_file only for spmm;\n"
           "               spmv uses x = (1, 2, 3, ...)\n"
           "\n"
           "Examples:\n"
           "  ./sparrow spmv all banded 200000 200000 2 0\n"
           "  ./sparrow spmm csr random 100000 1000 0.01 1000 0.1\n"
           "  ./sparrow spmm all file data/example_A.mtx data/example_B.mtx\n");
}

// random with density param, or banded with half-width param
static CooMatrix generateMatrix(bool banded, int rows, int cols, double param, unsigned seed)
{
    if (banded)
    {
        return generateBanded(rows, cols, static_cast<int>(param), seed);
    }
    return generateRandom(rows, cols, static_cast<float>(param), seed);
}

// Number of nonzeros a generated matrix will have, known before generating it
static double expectedNnz(bool banded, int rows, int cols, double param)
{
    if (banded)
    {
        // 2k + 1 per row, but never more than the whole row
        double perRow = 2.0 * param + 1.0;
        if (perRow > cols)
        {
            perRow = cols;
        }
        return perRow * rows;
    }
    return static_cast<double>(rows) * cols * param;
}

// Checks param of a generated matrix: density 0 < d <= 1, or half-width k >= 0.
// Returns what is wrong, or nullptr if it is fine.
static const char* wrongParam(bool banded, double param)
{
    if (banded)
    {
        if (param < 0)
        {
            return "the half-width must be at least 0";
        }
        return nullptr;
    }
    if (param <= 0)
    {
        return "the density must be greater than 0";
    }
    if (param > 1)
    {
        return "the density must be at most 1";
    }
    return nullptr;
}

// "  A: random 1000 x 1000, density 0.01: nnz = 10023 (10.0 per row)"
static void printMatrix(const char* name, bool banded, double param, const CooMatrix& a)
{
    if (banded)
    {
        printf("  %s: banded %d x %d, half-width %d", name, a.rows, a.cols, static_cast<int>(param));
    }
    else
    {
        printf("  %s: random %d x %d, density %g", name, a.rows, a.cols, param);
    }
    printf(": nnz = %d (%.1f per row)\n", a.nnz(), static_cast<double>(a.nnz()) / a.rows);
}

// SpMV with a generated A and a random x
static bool runSpmv(bool banded, int n, int m, double param, Format format, unsigned seed)
{
    printf("\nSpMV y = A x\n");
    double start = cpuTimeMs();
    CooMatrix a = generateMatrix(banded, n, m, param, seed);
    std::vector<float> x = generateVector(m, seed + 1);
    double generateMs = cpuTimeMs() - start;

    printMatrix("A", banded, param, a);
    printf("  generated A and x in %.1f ms\n", generateMs);
    return benchmarkSpmv(a, x, format);
}

// SpMM with generated A (n x m) and B (m x p) of the same type
static bool runSpmm(bool banded, int n, int m, int p, double paramA, double paramB, Format format,
                    unsigned seed)
{
    printf("\nSpMM C = A B\n");
    double start = cpuTimeMs();
    CooMatrix a = generateMatrix(banded, n, m, paramA, seed);
    CooMatrix b = generateMatrix(banded, m, p, paramB, seed + 1);
    double generateMs = cpuTimeMs() - start;

    printMatrix("A", banded, paramA, a);
    printMatrix("B", banded, paramB, b);
    printf("  generated A and B in %.1f ms\n", generateMs);
    return benchmarkSpmm(a, b, format);
}

// SpMV (fileB == nullptr) or SpMM with matrices read from Matrix Market files
static bool runFiles(Format format, const char* fileA, const char* fileB)
{
    if (fileB == nullptr)
    {
        printf("\nSpMV y = A x\n");
    }
    else
    {
        printf("\nSpMM C = A B\n");
    }

    CooMatrix a;
    double start = cpuTimeMs();
    if (!readMatrixMarket(fileA, a))
    {
        return false;
    }
    printf("  A: %s, %d x %d: nnz = %d, read in %.1f ms\n",
           fileA, a.rows, a.cols, a.nnz(), cpuTimeMs() - start);

    if (fileB == nullptr)
    {
        // x = (1, 2, 3, ...) is known, so a small result can be checked by hand
        std::vector<float> x(a.cols);
        for (int j = 0; j < a.cols; j++)
        {
            x[j] = static_cast<float>(j + 1);
        }
        printf("  x = (1, 2, ..., %d)\n", a.cols);
        return benchmarkSpmv(a, x, format);
    }

    CooMatrix b;
    start = cpuTimeMs();
    if (!readMatrixMarket(fileB, b))
    {
        return false;
    }
    printf("  B: %s, %d x %d: nnz = %d, read in %.1f ms\n",
           fileB, b.rows, b.cols, b.nnz(), cpuTimeMs() - start);

    if (b.rows != a.cols)
    {
        printf("  Error: A has %d columns, so B must have %d rows\n", a.cols, a.cols);
        return false;
    }
    if (static_cast<double>(a.rows) * b.cols > MAX_C_ELEMENTS)
    {
        printf("  Error: the dense C would have more than %.0f elements\n", MAX_C_ELEMENTS);
        return false;
    }
    return benchmarkSpmm(a, b, format);
}

// All tests, every kernel and cuSPARSE, every result checked against the CPU
static bool runAll()
{
    // first how to run it on your own data, then all the tests
    printUsage();
    printf("\nNo arguments given, so all the tests run:\n");

    bool allOk = true;

    // 1. small examples with results computed by hand (see the comments in the files):
    //    y = (-11, 6, 9.5, 0, 18) and the 5 x 3 matrix C
    printf("\n=== 1. Small examples, results computed by hand in the comments of data/example_*.mtx ===\n");
    allOk = runFiles(FORMAT_ALL, "data/example_A.mtx", nullptr) && allOk;
    allOk = runFiles(FORMAT_ALL, "data/example_A.mtx", "data/example_B.mtx") && allOk;

    // 2. SpMV, different sparsity: random 500000 x 500000, 3 to 65 nonzeros per row
    //    (the same row lengths as the banded matrices below, so the two can be compared)
    printf("\n=== 2. SpMV, different sparsity: random A with 3, 9, 17, 33 and 65 nonzeros per row ===\n");
    allOk = runSpmv(false, 500000, 500000, 3.0 / 500000, FORMAT_ALL, 1) && allOk;
    allOk = runSpmv(false, 500000, 500000, 9.0 / 500000, FORMAT_ALL, 3) && allOk;
    allOk = runSpmv(false, 500000, 500000, 17.0 / 500000, FORMAT_ALL, 5) && allOk;
    allOk = runSpmv(false, 500000, 500000, 33.0 / 500000, FORMAT_ALL, 7) && allOk;
    allOk = runSpmv(false, 500000, 500000, 65.0 / 500000, FORMAT_ALL, 9) && allOk;

    // 3. SpMV, different band width: banded 500000 x 500000, half-width 1 to 32 (3 to 65 per row)
    printf("\n=== 3. SpMV, different band width: banded A, half-width 1 to 32 (the same row lengths as in 2.) ===\n");
    allOk = runSpmv(true, 500000, 500000, 1, FORMAT_ALL, 11) && allOk;
    allOk = runSpmv(true, 500000, 500000, 4, FORMAT_ALL, 13) && allOk;
    allOk = runSpmv(true, 500000, 500000, 8, FORMAT_ALL, 15) && allOk;
    allOk = runSpmv(true, 500000, 500000, 16, FORMAT_ALL, 17) && allOk;
    allOk = runSpmv(true, 500000, 500000, 32, FORMAT_ALL, 19) && allOk;

    // 4. SpMM, different sparsity of B: A 100000 x 1000 with 1M nonzeros (10 per row),
    //    B 1000 x 1000 with 1, 10 and 100 nonzeros per row
    printf("\n=== 4. SpMM, different sparsity of B: A with 1M nonzeros, B 1000 x 1000 with 1, 10 and 100 per row ===\n");
    allOk = runSpmm(false, 100000, 1000, 1000, 0.01, 0.001, FORMAT_ALL, 21) && allOk;
    allOk = runSpmm(false, 100000, 1000, 1000, 0.01, 0.01, FORMAT_ALL, 23) && allOk;
    allOk = runSpmm(false, 100000, 1000, 1000, 0.01, 0.1, FORMAT_ALL, 25) && allOk;

    // 5. SpMM, different band width: A and B banded 10000 x 10000, half-width 1, 8 and 32
    printf("\n=== 5. SpMM, different band width: A and B banded 10000 x 10000, half-width 1, 8 and 32 ===\n");
    allOk = runSpmm(true, 10000, 10000, 10000, 1, 1, FORMAT_ALL, 27) && allOk;
    allOk = runSpmm(true, 10000, 10000, 10000, 8, 8, FORMAT_ALL, 29) && allOk;
    allOk = runSpmm(true, 10000, 10000, 10000, 32, 32, FORMAT_ALL, 31) && allOk;

    return allOk;
}

// Wrong command line: what is wrong, then the correct syntax
static int wrongCall(const char* message)
{
    printf("Error: %s\n\n", message);
    printUsage();
    return EXIT_FAILURE;
}

// The last line of every run
static int finish(bool allOk)
{
    if (allOk)
    {
        printf("\nall checks passed\n");
        return EXIT_SUCCESS;
    }
    printf("\nFAILED, see the messages above\n");
    return EXIT_FAILURE;
}

int main(int argc, char** argv)
{
    // every line is printed at once, also when the output goes to a file
    setvbuf(stdout, nullptr, _IOLBF, 0);

    // no arguments: all the tests
    if (argc == 1)
    {
        return finish(runAll());
    }
    if (argc < 4)
    {
        return wrongCall("too few arguments");
    }

    bool spmm = false;
    if (strcmp(argv[1], "spmv") == 0)
    {
        spmm = false;
    }
    else if (strcmp(argv[1], "spmm") == 0)
    {
        spmm = true;
    }
    else
    {
        return wrongCall("operation must be spmv or spmm");
    }

    Format format = FORMAT_ALL;
    if (strcmp(argv[2], "coo") == 0)
    {
        format = FORMAT_COO;
    }
    else if (strcmp(argv[2], "csr") == 0)
    {
        format = FORMAT_CSR;
    }
    else if (strcmp(argv[2], "csc") == 0)
    {
        format = FORMAT_CSC;
    }
    else if (strcmp(argv[2], "all") != 0)
    {
        return wrongCall("format must be coo, csr, csc or all");
    }

    // matrices from files
    if (strcmp(argv[3], "file") == 0)
    {
        if (spmm)
        {
            if (argc != 6)
            {
                return wrongCall("spmm with files needs A_file and B_file");
            }
            return finish(runFiles(format, argv[4], argv[5]));
        }
        if (argc != 5)
        {
            return wrongCall("spmv with a file needs only A_file");
        }
        return finish(runFiles(format, argv[4], nullptr));
    }

    // generated matrices
    bool banded = false;
    if (strcmp(argv[3], "random") == 0)
    {
        banded = false;
    }
    else if (strcmp(argv[3], "banded") == 0)
    {
        banded = true;
    }
    else
    {
        return wrongCall("matrix_type must be random, banded or file");
    }
    if (argc < 8)
    {
        return wrongCall("random and banded need n m param p");
    }
    if (argc > 9)
    {
        return wrongCall("too many arguments");
    }
    if (argc == 9 && !spmm)
    {
        return wrongCall("paramB is only for spmm");
    }

    // atoi and atof give 0 for text that is not a number, which the checks below reject
    int n = atoi(argv[4]);
    int m = atoi(argv[5]);
    double param = atof(argv[6]);
    int p = atoi(argv[7]);

    // B has its own param only when it is given
    double paramB = param;
    if (argc == 9)
    {
        paramB = atof(argv[8]);
    }

    if (n < 1)
    {
        return wrongCall("n must be at least 1");
    }
    if (m < 1)
    {
        return wrongCall("m must be at least 1");
    }
    if (spmm && p < 1)
    {
        return wrongCall("p must be at least 1 for spmm");
    }
    if (wrongParam(banded, param) != nullptr)
    {
        return wrongCall(wrongParam(banded, param));
    }
    if (wrongParam(banded, paramB) != nullptr)
    {
        return wrongCall(wrongParam(banded, paramB));
    }

    if (expectedNnz(banded, n, m, param) > MAX_NNZ)
    {
        return wrongCall("A would have more than 200M nonzeros (too much host memory)");
    }
    if (!spmm)
    {
        return finish(runSpmv(banded, n, m, param, format, 1));
    }

    if (expectedNnz(banded, m, p, paramB) > MAX_NNZ)
    {
        return wrongCall("B would have more than 200M nonzeros (too much host memory)");
    }
    if (static_cast<double>(n) * p > MAX_C_ELEMENTS)
    {
        return wrongCall("the dense C would have more than 250M elements (too much host memory)");
    }
    return finish(runSpmm(banded, n, m, p, param, paramB, format, 1));
}
