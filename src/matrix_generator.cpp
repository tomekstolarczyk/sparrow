#include "matrix_generator.h"

#include <algorithm>
#include <random>

CooMatrix generateRandom(int rows, int cols, float density, unsigned seed)
{
    // generator liczb losowych i trzy rozklady: dlugosc wiersza, kolumna, wartosc
    std::mt19937 rng(seed);
    std::binomial_distribution<int> rowLength(cols, density);
    std::uniform_int_distribution<int> randomCol(0, cols - 1);
    std::uniform_real_distribution<float> randomVal(-1.0f, 1.0f);

    CooMatrix coo;
    coo.rows = rows;
    coo.cols = cols;

    // wiemy mniej wiecej ile bedzie niezer 
    size_t expectedNnz = static_cast<size_t>(static_cast<double>(rows) * cols * density);
    coo.row.reserve(expectedNnz);
    coo.col.reserve(expectedNnz);
    coo.val.reserve(expectedNnz);

    std::vector<int> rowCols; // kolumny biezacego wiersza
    std::vector<bool> taken(cols, false); // kolumna wylosowana drugi raz jest pomijana wiec nie ma duplikatow

    for (int i = 0; i < rows; i++)
    {
        // losujemy ile niezer ma wiersz i
        int k = rowLength(rng);

        // losujemy k roznych kolumn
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

        // COO jest posortowane po wierszach a w wierszu po kolumnach
        std::sort(rowCols.begin(), rowCols.end());

        // dopisujemy wiersz i do macierzy
        for (int c : rowCols)
        {
            coo.row.push_back(i);
            coo.col.push_back(c);
            coo.val.push_back(randomVal(rng));
            taken[c] = false; // sprzatamy przed nastepnym wierszem
        }
    }

    return coo;
}

CooMatrix generateBanded(int rows, int cols, int halfWidth, unsigned seed)
{
    // ksztalt macierzy jest staly, losowe sa tylko wartosci
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> randomVal(-1.0f, 1.0f);

    CooMatrix coo;
    coo.rows = rows;
    coo.cols = cols;

    // gorne ograniczenie: kazdy wiersz ma najwyzej 2 * halfWidth + 1 niezer
    size_t expectedNnz = static_cast<size_t>(rows) * (2 * halfWidth + 1);
    coo.row.reserve(expectedNnz);
    coo.col.reserve(expectedNnz);
    coo.val.reserve(expectedNnz);

    // pelne pasmo: kazdy element w pasmie jest niezerem
    for (int i = 0; i < rows; i++)
    {
        // pasmo wiersza i to kolumny od i-halfWidth do i+halfWidth, przyciete do macierzy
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
