#pragma once

#include <vector>

#include "sparse_formats.h"

// losowe dane do testow, wartosci losowane z przedzialu [-1, 1)

// kazdy element jest niezerem z prawdopodobienstwem density
CooMatrix generateRandom(int rows, int cols, float density, unsigned seed);

// pelne pasmo: element (i, c) jest niezerem gdy |i - c| <= halfWidth
CooMatrix generateBanded(int rows, int cols, int halfWidth, unsigned seed);

// gesty wektor o podanym rozmiarze
std::vector<float> generateVector(int size, unsigned seed);
