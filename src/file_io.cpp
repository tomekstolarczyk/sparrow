#include "file_io.h"

#include <cmath>
#include <cstdio>

// czyta macierz z juz otwartego pliku
static bool parseMatrix(FILE* f, CooMatrix& coo)
{
    // 1. pierwsza linia: wiersze, kolumny, liczba niezer
    int nnz = 0;
    if (fscanf(f, "%d ,%d ,%d", &coo.rows, &coo.cols, &nnz) != 3)
    {
        fprintf(stderr, "Matrix file: the first line should be 'rows, cols, nnz'\n");
        return false;
    }
    if (coo.rows <= 0 || coo.cols <= 0 || nnz < 0)
    {
        fprintf(stderr, "Matrix file: bad sizes %d x %d, nnz = %d\n", coo.rows, coo.cols, nnz);
        return false;
    }

    // 2. niezera, jedno w linii: wiersz, kolumna, wartosc
    coo.row.resize(nnz);
    coo.col.resize(nnz);
    coo.val.resize(nnz);
    for (int e = 0; e < nnz; e++)
    {
        if (fscanf(f, "%d ,%d ,%f", &coo.row[e], &coo.col[e], &coo.val[e]) != 3)
        {
            fprintf(stderr, "Matrix file: line %d should be 'row, col, value'\n", e + 2);
            return false;
        }
        if (coo.row[e] < 0 || coo.row[e] >= coo.rows)
        {
            fprintf(stderr, "Matrix file: line %d has row %d outside the matrix\n", e + 2, coo.row[e]);
            return false;
        }
        if (coo.col[e] < 0 || coo.col[e] >= coo.cols)
        {
            fprintf(stderr, "Matrix file: line %d has column %d outside the matrix\n", e + 2, coo.col[e]);
            return false;
        }
    }

    // 3. COO posortowane po wierszach a w wierszu po kolumnach 
    for (int e = 1; e < nnz; e++)
    {
        if (coo.row[e] < coo.row[e - 1])
        {
            fprintf(stderr, "Matrix file: entries must be sorted by row (line %d)\n", e + 2);
            return false;
        }
        if (coo.row[e] == coo.row[e - 1] && coo.col[e] <= coo.col[e - 1])
        {
            fprintf(stderr, "Matrix file: entries of a row must be sorted by column (line %d)\n", e + 2);
            return false;
        }
    }

    return true;
}

// czyta wektor z juz otwartego pliku
static bool parseVector(FILE* f, std::vector<float>& x)
{
    // 1. pierwsza linia: liczba elementow
    int size = 0;
    if (fscanf(f, "%d", &size) != 1)
    {
        fprintf(stderr, "Vector file: the first line should be the number of elements\n");
        return false;
    }
    if (size <= 0)
    {
        fprintf(stderr, "Vector file: bad number of elements %d\n", size);
        return false;
    }

    // 2. elementy, jeden w linii
    x.resize(size);
    for (int i = 0; i < size; i++)
    {
        if (fscanf(f, "%f", &x[i]) != 1)
        {
            fprintf(stderr, "Vector file: line %d should be a number\n", i + 2);
            return false;
        }
    }

    return true;
}

bool readMatrixFile(const char* path, CooMatrix& coo)
{
    FILE* f = fopen(path, "r");
    if (!f)
    {
        fprintf(stderr, "Cannot open file '%s'\n", path);
        return false;
    }

    bool ok = parseMatrix(f, coo);

    fclose(f);
    return ok;
}

bool readVectorFile(const char* path, std::vector<float>& x)
{
    FILE* f = fopen(path, "r");
    if (!f)
    {
        fprintf(stderr, "Cannot open file '%s'\n", path);
        return false;
    }

    bool ok = parseVector(f, x);

    fclose(f);
    return ok;
}

// --------------------------------------------------------------------------------------------

// true jesli liczba z 4 miejscami po przecinku nie jest zerem
static bool isNonzero(float value)
{
    return std::fabs(value) >= 0.00005;
}

bool writeVectorFile(const char* path, const std::vector<float>& y)
{
    FILE* f = fopen(path, "w");
    if (!f)
    {
        fprintf(stderr, "Cannot create file '%s'\n", path);
        return false;
    }

    // wektor zapisujemy caly, zera tez
    fprintf(f, "%zu\n", y.size());
    for (size_t i = 0; i < y.size(); i++)
    {
        // "-0.0000" -> 0.0000
        float value = y[i];
        if (!isNonzero(value))
        {
            value = 0.0f;
        }
        fprintf(f, "%.4f\n", value);
    }

    fclose(f);
    return true;
}

bool writeMatrixFile(const char* path, int rows, int cols, const std::vector<float>& c)
{
    FILE* f = fopen(path, "w");
    if (!f)
    {
        fprintf(stderr, "Cannot create file '%s'\n", path);
        return false;
    }

    // C liczymy jako geste, a do pliku trafiaja tylko elementy ktore z 4 miejscami nie sa zerem
    // 1. pierwsza linia potrzebuje liczby niezer, wiec najpierw je liczymy
    size_t nnz = 0;
    for (size_t e = 0; e < c.size(); e++)
    {
        if (isNonzero(c[e]))
        {
            nnz++;
        }
    }
    fprintf(f, "%d, %d, %zu\n", rows, cols, nnz);

    // 2. niezera wierszami, a w wierszu po kolumnach, tak jak w plikach wejsciowych
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            float value = c[static_cast<size_t>(i) * cols + j];
            if (isNonzero(value))
            {
                fprintf(f, "%d, %d, %.4f\n", i, j, value);
            }
        }
    }

    fclose(f);
    return true;
}
