#pragma once

#include <vector>

#include "sparse_formats.h"

// Random test data. Values are drawn from [-1, 1). 

// Every element is nonzero with probability density
CooMatrix generateRandom(int rows, int cols, float density, unsigned seed);

// Full band: element (i, c) is nonzero when |i - c| <= halfWidth
CooMatrix generateBanded(int rows, int cols, int halfWidth, unsigned seed);

// Dense vector of a given size
std::vector<float> generateVector(int size, unsigned seed);
