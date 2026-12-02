#include "matrix_market_reader.h"

#include <cstdio>
#include <cstring>

// czyta wszystko z juz otwartego pliku
static bool parse(FILE* f, CooMatrix& coo)
{
    char line[1024];

    // 1. naglowek: tylko macierz rzadka (coordinate) z liczbami (real albo integer) zapisana cala (general)
    if (!fgets(line, sizeof(line), f))
    {
        fprintf(stderr, "Matrix Market: the file is empty\n");
        return false;
    }

    // w sscanf %% to zwykly znak %
    char format[64], field[64], symmetry[64];
    if (sscanf(line, "%%%%MatrixMarket matrix %63s %63s %63s", format, field, symmetry) != 3)
    {
        fprintf(stderr, "Matrix Market: missing '%%%%MatrixMarket matrix' header line\n");
        return false;
    }
    if (strcmp(format, "coordinate") != 0)
    {
        fprintf(stderr, "Matrix Market: only 'coordinate' (sparse) files are supported\n");
        return false;
    }
    if (strcmp(field, "real") != 0 && strcmp(field, "integer") != 0)
    {
        fprintf(stderr, "Matrix Market: only 'real' or 'integer' values are supported, not '%s'\n", field);
        return false;
    }
    if (strcmp(symmetry, "general") != 0)
    {
        fprintf(stderr, "Matrix Market: only 'general' matrices are supported, not '%s'\n", symmetry);
        return false;
    }

    // 2. pomijamy komentarze i puste linie (pusta linia z Windowsa to "\r\n")
    do
    {
        if (!fgets(line, sizeof(line), f))
        {
            fprintf(stderr, "Matrix Market: missing size line\n");
            return false;
        }
    } while (line[0] == '%' || line[0] == '\n' || line[0] == '\r');

    // 3. linia z rozmiarami: wiersze, kolumny, liczba niezer
    int nnz = 0;
    if (sscanf(line, "%d %d %d", &coo.rows, &coo.cols, &nnz) != 3)
    {
        fprintf(stderr, "Matrix Market: the size line should be 'rows cols nnz'\n");
        return false;
    }
    if (coo.rows <= 0 || coo.cols <= 0 || nnz < 0)
    {
        fprintf(stderr, "Matrix Market: bad sizes %d x %d, nnz = %d\n", coo.rows, coo.cols, nnz);
        return false;
    }

    // 4. niezera, jedno w linii: wiersz, kolumna, wartosc
    coo.row.resize(nnz);
    coo.col.resize(nnz);
    coo.val.resize(nnz);
    for (int e = 0; e < nnz; e++)
    {
        int i, j;
        float v;
        if (fscanf(f, "%d %d %f", &i, &j, &v) != 3)
        {
            fprintf(stderr, "Matrix Market: entry %d is missing or malformed\n", e + 1);
            return false;
        }
        // plik liczy od 1 wiec dobre wiersze to 1..rows a kolumny 1..cols
        if (i < 1 || i > coo.rows)
        {
            fprintf(stderr, "Matrix Market: entry %d has row %d outside the matrix\n", e + 1, i);
            return false;
        }
        if (j < 1 || j > coo.cols)
        {
            fprintf(stderr, "Matrix Market: entry %d has column %d outside the matrix\n", e + 1, j);
            return false;
        }

        // plik liczy od 1, my od 0
        coo.row[e] = i - 1;
        coo.col[e] = j - 1;
        coo.val[e] = v;
    }

    // 5. nasze COO musi byc posortowane po wierszach a w wierszu po kolumnach, wiec plik tez
    for (int e = 1; e < nnz; e++)
    {
        if (coo.row[e] < coo.row[e - 1])
        {
            fprintf(stderr, "Matrix Market: entries must be sorted by row (entry %d)\n", e + 1);
            return false;
        }
        if (coo.row[e] == coo.row[e - 1] && coo.col[e] <= coo.col[e - 1])
        {
            fprintf(stderr, "Matrix Market: entries of a row must be sorted by column (entry %d)\n", e + 1);
            return false;
        }
    }

    return true;
}

bool readMatrixMarket(const char* path, CooMatrix& coo)
{
    FILE* f = fopen(path, "r");
    if (!f)
    {
        fprintf(stderr, "Cannot open file '%s'\n", path);
        return false;
    }

    bool ok = parse(f, coo);
    
    fclose(f);
    return ok;
}
