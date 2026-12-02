#include "matrix_market_reader.h"

#include <climits>
#include <cstdio>
#include <cstring>

// Counting sort of the elements by one key (rows or columns), the same idea as
// in cooToCsc. Elements with the same key keep their old order.
static CooMatrix sortByKey(const CooMatrix& coo, const std::vector<int>& key, int numKeys)
{
    // 1. count elements with every key
    std::vector<int> count(numKeys, 0);
    for (int e = 0; e < coo.nnz(); e++)
    {
        count[key[e]]++;
    }

    // 2. elements with key k start at start[k]
    std::vector<int> start(numKeys + 1);
    start[0] = 0;
    for (int k = 0; k < numKeys; k++)
    {
        start[k + 1] = start[k] + count[k];
    }

    // 3. put every element into its place
    CooMatrix sorted;
    sorted.rows = coo.rows;
    sorted.cols = coo.cols;
    sorted.row.resize(coo.nnz());
    sorted.col.resize(coo.nnz());
    sorted.val.resize(coo.nnz());
    std::vector<int> placed(numKeys, 0); // how many elements with key k are already in place

    for (int e = 0; e < coo.nnz(); e++)
    {
        int k = key[e];
        int pos = start[k] + placed[k];
        sorted.row[pos] = coo.row[e];
        sorted.col[pos] = coo.col[e];
        sorted.val[pos] = coo.val[e];
        placed[k]++;
    }

    return sorted;
}

// Reads everything from an already opened file.
static bool parse(FILE* f, CooMatrix& coo)
{
    char line[1024];

    // 1. banner: tells what kind of matrix the file holds
    char object[64], format[64], field[64], symmetry[64];

    // read the first line of the file
    if (!fgets(line, sizeof(line), f))
    {
        fprintf(stderr, "Matrix Market: the file is empty\n");
        return false;
    }

    // split it into four words after %%MatrixMarket
    if (sscanf(line, "%%%%MatrixMarket %63s %63s %63s %63s", object, format, field, symmetry) != 4)
    {
        fprintf(stderr, "Matrix Market: missing %%%%MatrixMarket header line\n");
        return false;
    }

    // only sparse matrices ("coordinate" means a list of nonzeros, i.e. COO)
    if (strcmp(object, "matrix") != 0)
    {
        fprintf(stderr, "Matrix Market: the file does not hold a matrix\n");
        return false;
    }
    if (strcmp(format, "coordinate") != 0)
    {
        fprintf(stderr, "Matrix Market: only 'coordinate' (sparse) files are supported\n");
        return false;
    }

    // kind of numbers: real and integer are read the same way, pattern has no values
    bool pattern = false;
    if (strcmp(field, "real") == 0 || strcmp(field, "integer") == 0)
    {
        pattern = false;
    }
    else if (strcmp(field, "pattern") == 0)
    {
        pattern = true;
    }
    else
    {
        fprintf(stderr, "Matrix Market: unsupported field '%s'\n", field);
        return false;
    }

    // whole matrix (general) or only one triangle of it (symmetric)
    bool symmetric = false;
    if (strcmp(symmetry, "general") == 0)
    {
        symmetric = false;
    }
    else if (strcmp(symmetry, "symmetric") == 0)
    {
        symmetric = true;
    }
    else
    {
        fprintf(stderr, "Matrix Market: unsupported symmetry '%s'\n", symmetry);
        return false;
    }

    // 2. skip comment lines and empty lines (an empty line from Windows is "\r\n")
    do
    {
        if (!fgets(line, sizeof(line), f))
        {
            fprintf(stderr, "Matrix Market: missing size line\n");
            return false;
        }
    } while (line[0] == '%' || line[0] == '\n' || line[0] == '\r');

    long long fileNnz = 0; // 64-bit, so a too large value is detected instead of overflowing
    if (sscanf(line, "%d %d %lld", &coo.rows, &coo.cols, &fileNnz) != 3)
    {
        fprintf(stderr, "Matrix Market: the size line should be 'rows cols nnz'\n");
        return false;
    }
    if (coo.rows <= 0 || coo.cols <= 0 || fileNnz < 0)
    {
        fprintf(stderr, "Matrix Market: bad sizes %d x %d, nnz = %lld\n", coo.rows, coo.cols, fileNnz);
        return false;
    }

    // a symmetric file stores one triangle, the full matrix can have twice as many nonzeros
    long long maxNnz = fileNnz;
    if (symmetric)
    {
        maxNnz = 2 * fileNnz;
    }
    if (maxNnz > INT_MAX)
    {
        fprintf(stderr, "Matrix Market: too many nonzeros for 32-bit indices\n");
        return false;
    }

    coo.row.clear();
    coo.col.clear();
    coo.val.clear();
    coo.row.reserve(maxNnz);
    coo.col.reserve(maxNnz);
    coo.val.reserve(maxNnz);

    // 3. entries
    for (long long k = 0; k < fileNnz; k++)
    {
        int i, j;
        float v = 1.0f; // pattern files have no values, every nonzero is 1
        bool readOk;
        if (pattern)
        {
            readOk = fscanf(f, "%d %d", &i, &j) == 2;
        }
        else
        {
            readOk = fscanf(f, "%d %d %f", &i, &j, &v) == 3;
        }

        if (!readOk)
        {
            fprintf(stderr, "Matrix Market: entry %lld is missing or malformed\n", k + 1);
            return false;
        }
        // the file counts from 1, so valid rows are 1..rows and valid columns 1..cols
        if (i < 1 || i > coo.rows)
        {
            fprintf(stderr, "Matrix Market: entry %lld has row %d outside the matrix\n", k + 1, i);
            return false;
        }
        if (j < 1 || j > coo.cols)
        {
            fprintf(stderr, "Matrix Market: entry %lld has column %d outside the matrix\n", k + 1, j);
            return false;
        }

        // the file counts from 1, we count from 0
        coo.row.push_back(i - 1);
        coo.col.push_back(j - 1);
        coo.val.push_back(v);

        // symmetric: (i, j) also means (j, i), except on the diagonal
        if (symmetric && i != j)
        {
            coo.row.push_back(j - 1);
            coo.col.push_back(i - 1);
            coo.val.push_back(v);
        }
    }

    // 4. sort by row, then by column: first by column, then by row. The second
    // sort keeps the order inside every row, so the columns there stay sorted.
    CooMatrix byCol = sortByKey(coo, coo.col, coo.cols);
    coo = sortByKey(byCol, byCol.row, byCol.rows);

    // after sorting, a repeated (row, col) pair would be right next to itself
    for (int e = 1; e < coo.nnz(); e++)
    {
        if (coo.row[e] == coo.row[e - 1] && coo.col[e] == coo.col[e - 1])
        {
            fprintf(stderr, "Matrix Market: duplicate entry (%d, %d)\n", coo.row[e] + 1, coo.col[e] + 1);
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
