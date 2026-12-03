#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "benchmark.h"
#include "file_io.h"
#include "matrix_generator.h"
#include "sparse_formats.h"

// main: czyta linie polecen, przygotowuje dane (generuje albo wczytuje z plikow)
// i wola benchmarkSpmv / benchmarkSpmm, ktore robia reszte (patrz benchmark.h),
// a wynik danych z plikow zapisuje do pliku

// projekt zaklada 4-bajtowe indeksy int i 4-bajtowe wartosci float (patrz dokumentacja)
static_assert(sizeof(int) == 4 && sizeof(float) == 4, "expected 4-byte int and float");

// limity pamieci CPU, zeby za duze dane dawaly komunikat a nie crash:
static const double MAX_NNZ = 200e6;
static const double MAX_C_ELEMENTS = 250e6;

static void printUsage()
{
    printf("Usage:\n"
           "  ./sparrow                                                    all tests\n"
           "  ./sparrow operation format matrix_type n m param p [paramB]  one run, generated matrices\n"
           "  ./sparrow spmv format file A_file x_file y_file              one run, y = A x from files\n"
           "  ./sparrow spmm format file A_file B_file C_file              one run, C = A B from files\n"
           "\n"
           "  operation    spmv (y = A x) or spmm (C = A B, A and B sparse)\n"
           "  format       coo, csr, csc or all\n"
           "  matrix_type  random: param = density, 0 < param <= 1\n"
           "               banded: param = half-width k >= 0 (nonzeros where |i - j| <= k)\n"
           "  n m          A is n x m\n"
           "  p            spmm: B is m x p, of the same type as A; spmv: not used, give 0\n"
           "  paramB       spmm only, optional: param of B (without it B has the same param as A)\n"
           "  files        text, indices from 0, the result (y_file or C_file) is written in the same format:\n"
           "                 matrix: first line 'rows, cols, nnz', then 'row, col, value' sorted by row and column\n"
           "                 vector: first line 'size', then one element per line\n"
           "\n"
           "Examples:\n"
           "  ./sparrow spmv all banded 200000 200000 2 0\n"
           "  ./sparrow spmm csr random 100000 1000 0.01 1000 0.1\n"
           "  ./sparrow spmv all file data/example_A.csv data/example_x.csv y.csv\n"
           "  ./sparrow spmm all file data/MC2.csv data/MR2.csv C.csv\n");
}

// losowa z gestoscia param albo pasmowa z polszerokoscia param
static CooMatrix generateMatrix(bool banded, int rows, int cols, double param, unsigned seed)
{
    if (banded)
    {
        return generateBanded(rows, cols, static_cast<int>(param), seed);
    }
    return generateRandom(rows, cols, static_cast<float>(param), seed);
}

// ile niezer bedzie miala generowana macierz, liczone z samych argumentow zanim ja wygenerujemy
// (zeby sprawdzic limit, a nie wywrocic sie w polowie generowania)
static double expectedNnz(bool banded, int rows, int cols, double param)
{
    if (banded)
    {
        return rows * (2.0 * param + 1.0); // najwyzej 2k + 1 niezer na wiersz
    }
    return static_cast<double>(rows) * cols * param; 
}

// sprawdza param generowanej macierzy: gestosc 0 < d <= 1 albo polszerokosc k >= 0
// zwraca co jest zle albo nullptr jesli wszystko ok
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

// "A: random 1000 x 1000, density 0.01: nnz = 10023 (10.0 per row)"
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

// SpMV z wygenerowanym A i losowym x
static bool runSpmv(bool banded, int n, int m, double param, Format format, unsigned seed)
{
    printf("\nSpMV y = A x\n");
    double start = cpuTimeMs();
    CooMatrix a = generateMatrix(banded, n, m, param, seed);
    std::vector<float> x = generateVector(m, seed + 1);
    double generateMs = cpuTimeMs() - start;

    printMatrix("A", banded, param, a);
    printf("  generated A and x in %.1f ms\n", generateMs);
    std::vector<float> y; // wynik GPU, przy danych generowanych nie jest zapisywany
    return benchmarkSpmv(a, x, format, y);
}

// SpMM z wygenerowanymi A (n x m) i B (m x p): obie losowe albo obie pasmowe,
// ale gestosc albo pasmo kazda ma swoje (paramA, paramB)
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
    std::vector<float> c; // wynik GPU, przy danych generowanych nie jest zapisywany
    return benchmarkSpmm(a, b, format, c);
}

// czyta macierz z pliku i wypisuje co wczytal i w jakim czasie
static bool readMatrix(const char* name, const char* path, CooMatrix& matrix)
{
    double start = cpuTimeMs();
    if (!readMatrixFile(path, matrix))
    {
        return false;
    }
    printf("  %s: %s, %d x %d: nnz = %d, read in %.1f ms\n",
           name, path, matrix.rows, matrix.cols, matrix.nnz(), cpuTimeMs() - start);
    return true;
}

// SpMV z plikow: A i x z plikow, wynik y z GPU zapisany do fileY
// (runAll podaje fileY = nullptr, wtedy wynik nie jest zapisywany)
static bool runSpmvFiles(Format format, const char* fileA, const char* fileX, const char* fileY)
{
    printf("\nSpMV y = A x\n");

    CooMatrix a;
    if (!readMatrix("A", fileA, a))
    {
        return false;
    }

    std::vector<float> x;
    double start = cpuTimeMs();
    if (!readVectorFile(fileX, x))
    {
        return false;
    }
    printf("  x: %s, %zu elements, read in %.1f ms\n", fileX, x.size(), cpuTimeMs() - start);

    if (static_cast<int>(x.size()) != a.cols)
    {
        printf("  Error: A has %d columns, so x must have %d elements\n", a.cols, a.cols);
        return false;
    }

    std::vector<float> y;
    bool allOk = benchmarkSpmv(a, x, format, y);

    if (fileY != nullptr)
    {
        start = cpuTimeMs();
        if (!writeVectorFile(fileY, y))
        {
            return false;
        }
        printf("  y written to %s in %.1f ms\n", fileY, cpuTimeMs() - start);
    }
    return allOk;
}

// SpMM z plikow: A i B z plikow, wynik C z GPU zapisany do fileC jako COO
// (runAll podaje fileC = nullptr, wtedy wynik nie jest zapisywany)
static bool runSpmmFiles(Format format, const char* fileA, const char* fileB, const char* fileC)
{
    printf("\nSpMM C = A B\n");

    CooMatrix a;
    CooMatrix b;
    if (!readMatrix("A", fileA, a))
    {
        return false;
    }
    if (!readMatrix("B", fileB, b))
    {
        return false;
    }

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

    std::vector<float> c;
    bool allOk = benchmarkSpmm(a, b, format, c);

    if (fileC != nullptr)
    {
        double start = cpuTimeMs();
        if (!writeMatrixFile(fileC, a.rows, b.cols, c))
        {
            return false;
        }
        printf("  C written to %s in %.1f ms\n", fileC, cpuTimeMs() - start);
    }
    return allOk;
}

// wszystkie testy: kazdy kernel i cuSPARSE, kazdy wynik sprawdzony z CPU
static bool runAll()
{
    // najpierw jak odpalic na wlasnych danych
    printUsage();
    printf("\nNo arguments given, so all the tests run:\n");

    bool allOk = true;

    // 1. dane z plikow: male przyklady z wynikami policzonymi recznie (data/example_y.csv i example_C.csv)
    // i przykladowe macierze (MC2 i MR2 w obie strony, RND1 i RND2)
    printf("\n=== 1. Data from files: small examples (results by hand in data/example_y.csv and example_C.csv) "
           "and the example matrices MC2, MR2, RND1, RND2 ===\n");
    allOk = runSpmvFiles(FORMAT_ALL, "data/example_A.csv", "data/example_x.csv", nullptr) && allOk;
    allOk = runSpmmFiles(FORMAT_ALL, "data/example_A.csv", "data/example_B.csv", nullptr) && allOk;
    allOk = runSpmmFiles(FORMAT_ALL, "data/MC2.csv", "data/MR2.csv", nullptr) && allOk;
    allOk = runSpmmFiles(FORMAT_ALL, "data/MR2.csv", "data/MC2.csv", nullptr) && allOk;
    allOk = runSpmmFiles(FORMAT_ALL, "data/RND1.csv", "data/RND2.csv", nullptr) && allOk;

    // 2. SpMV, rozna gestosc: losowa 500000 x 500000, od 3 do 65 niezer na wiersz
    // (te same dlugosci wierszy co pasmowe nizej, wiec da sie je porownac)
    printf("\n=== 2. SpMV, different sparsity: random A with 3, 9, 17, 33 and 65 nonzeros per row ===\n");
    allOk = runSpmv(false, 500000, 500000, 3.0 / 500000, FORMAT_ALL, 1) && allOk;
    allOk = runSpmv(false, 500000, 500000, 9.0 / 500000, FORMAT_ALL, 3) && allOk;
    allOk = runSpmv(false, 500000, 500000, 17.0 / 500000, FORMAT_ALL, 5) && allOk;
    allOk = runSpmv(false, 500000, 500000, 33.0 / 500000, FORMAT_ALL, 7) && allOk;
    allOk = runSpmv(false, 500000, 500000, 65.0 / 500000, FORMAT_ALL, 9) && allOk;

    // 3. SpMV, rozne pasmo: pasmowa 500000 x 500000, polszerokosc od 1 do 32 (od 3 do 65 na wiersz)
    printf("\n=== 3. SpMV, different band width: banded A, half-width 1 to 32 (the same row lengths as in 2.) ===\n");
    allOk = runSpmv(true, 500000, 500000, 1, FORMAT_ALL, 11) && allOk;
    allOk = runSpmv(true, 500000, 500000, 4, FORMAT_ALL, 13) && allOk;
    allOk = runSpmv(true, 500000, 500000, 8, FORMAT_ALL, 15) && allOk;
    allOk = runSpmv(true, 500000, 500000, 16, FORMAT_ALL, 17) && allOk;
    allOk = runSpmv(true, 500000, 500000, 32, FORMAT_ALL, 19) && allOk;

    // 4. SpMM, rozna gestosc B: A 100000 x 1000 z 1M niezer (10 na wiersz),
    // B 1000 x 1000 z 1, 10 i 100 niezerami na wiersz
    printf("\n=== 4. SpMM, different sparsity of B: A with 1M nonzeros, B 1000 x 1000 with 1, 10 and 100 per row ===\n");
    allOk = runSpmm(false, 100000, 1000, 1000, 0.01, 0.001, FORMAT_ALL, 21) && allOk;
    allOk = runSpmm(false, 100000, 1000, 1000, 0.01, 0.01, FORMAT_ALL, 23) && allOk;
    allOk = runSpmm(false, 100000, 1000, 1000, 0.01, 0.1, FORMAT_ALL, 25) && allOk;

    // 5. SpMM, rozne pasmo: A i B pasmowe 10000 x 10000, polszerokosc 1, 8 i 32
    printf("\n=== 5. SpMM, different band width: A and B banded 10000 x 10000, half-width 1, 8 and 32 ===\n");
    allOk = runSpmm(true, 10000, 10000, 10000, 1, 1, FORMAT_ALL, 27) && allOk;
    allOk = runSpmm(true, 10000, 10000, 10000, 8, 8, FORMAT_ALL, 29) && allOk;
    allOk = runSpmm(true, 10000, 10000, 10000, 32, 32, FORMAT_ALL, 31) && allOk;

    return allOk;
}

// zle wywolanie: co jest zle, a potem poprawna skladnia
static int wrongCall(const char* message)
{
    printf("Error: %s\n\n", message);
    printUsage();
    return EXIT_FAILURE;
}

// ostatnia linia kazdego uruchomienia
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
    // kazda linia wypisuje sie od razu, takze gdy wyjscie idzie do pliku
    setvbuf(stdout, nullptr, _IOLBF, 0);

    // ========== 1. bez argumentow: wszystkie testy ==========
    if (argc == 1)
    {
        return finish(runAll());
    }
    if (argc < 4)
    {
        return wrongCall("too few arguments");
    }

    // ========== 2. operacja i format ==========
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

    // ========== 3. dane z plikow ==========
    if (strcmp(argv[3], "file") == 0)
    {
        if (argc != 7)
        {
            return wrongCall("file needs three files: A_file, x_file (spmv) or B_file (spmm), and the result file");
        }
        if (spmm)
        {
            return finish(runSpmmFiles(format, argv[4], argv[5], argv[6]));
        }
        return finish(runSpmvFiles(format, argv[4], argv[5], argv[6]));
    }

    // ========== 4. macierze generowane: typ, liczby, sprawdzenia, limity ==========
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

    // "500000" -> 500000
    int n = atoi(argv[4]);
    int m = atoi(argv[5]);
    double param = atof(argv[6]);
    int p = atoi(argv[7]);

    // B ma wlasny param tylko gdy jest podany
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
