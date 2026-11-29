#include "matrix_generator.h"

#include <algorithm>
#include <random>

CooMatrix generateRandom(int rows, int cols, float density, unsigned seed)
{
    // random generator and three distributions: row length, column, value
    std::mt19937 rng(seed);
    std::binomial_distribution<int> rowLength(cols, density);
    std::uniform_int_distribution<int> randomCol(0, cols - 1);
    std::uniform_real_distribution<float> randomVal(-1.0f, 1.0f);

    CooMatrix coo;
    coo.rows = rows;
    coo.cols = cols;

    // we know roughly how many nonzeros there will be, so we reserve memory once
    size_t expectedNnz = static_cast<size_t>(static_cast<double>(rows) * cols * density);
    coo.row.reserve(expectedNnz);
    coo.col.reserve(expectedNnz);
    coo.val.reserve(expectedNnz);

    std::vector<int> rowCols; // columns of the current row
    std::vector<bool> taken(cols, false); // a column drawn again is skipped, so no duplicates

    for (int i = 0; i < rows; i++)
    {
        // draw the number of nonzeros in row i
        int k = rowLength(rng);

        // draw k different columns 
        rowCols.clear();
        while (static_cast<int>(rowCols.size()) < k)
        {
            int c = randomCol(rng);
            if (!taken[c])
            {
                taken[c] = true;
                rowCols.push_back(c);
            }
        }

        // COO is sorted by row, then by column
        std::sort(rowCols.begin(), rowCols.end());

        // append row i to the matrix
        for (int c : rowCols)
        {
            coo.row.push_back(i);
            coo.col.push_back(c);
            coo.val.push_back(randomVal(rng));
            taken[c] = false; // clean up for the next row
        }
    }

    return coo;
}

CooMatrix generateBanded(int rows, int cols, int halfWidth, unsigned seed)
{
    // the shape of the matrix is fixed, only the values are random
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> randomVal(-1.0f, 1.0f);

    CooMatrix coo;
    coo.rows = rows;
    coo.cols = cols;

    // upper bound: every row has at most 2 * halfWidth + 1 nonzeros
    size_t expectedNnz = static_cast<size_t>(rows) * (2 * halfWidth + 1);
    coo.row.reserve(expectedNnz);
    coo.col.reserve(expectedNnz);
    coo.val.reserve(expectedNnz);

    // full band: every element inside the band is nonzero
    for (int i = 0; i < rows; i++)
    {
        // band of row i is columns i-halfWidth .. i+halfWidth, cut to the matrix
        int first = std::max(0, i - halfWidth);
        int last = std::min(cols - 1, i + halfWidth);

        for (int c = first; c <= last; c++)
        {
            coo.row.push_back(i);
            coo.col.push_back(c);
            coo.val.push_back(randomVal(rng));
        }
    }

    return coo;
}

std::vector<float> generateVector(int size, unsigned seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> randomVal(-1.0f, 1.0f);

    std::vector<float> x(size);
    for (int i = 0; i < size; i++)
    {
        x[i] = randomVal(rng);
    }
    return x;
}
