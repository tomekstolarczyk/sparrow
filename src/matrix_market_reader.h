#pragma once

#include "sparse_formats.h"

// czyta macierz rzadka z pliku tekstowego w formacie Matrix Market coordinate:
//   %%MatrixMarket matrix coordinate real general
//   % komentarze
//   rows cols nnz
//   i j value        (jedna linia na niezero, indeksy od 1, posortowane po wierszach a w wierszu po kolumnach)
bool readMatrixMarket(const char* path, CooMatrix& coo);
