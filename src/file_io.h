#pragma once

#include <vector>

#include "sparse_formats.h"

// format plikow wejsciowych:
//
// indeksy od 0, liczby rozdzielone przecinkami
// niezera posortowane po wierszach, a w wierszu po kolumnach
//
// macierz (COO):
// wiersze, kolumny, liczba_niezer
// wiersz, kolumna, wartosc             
//
// wektor:
// liczba_elementow
// element
// ...

// przy zlym pliku komunikat i false
bool readMatrixFile(const char* path, CooMatrix& coo);
bool readVectorFile(const char* path, std::vector<float>& x);

// wyniki zapisujemy w tym samym formacie, wartosci z 4 miejscami po przecinku
// y jako wektor, a geste C (rows x cols, zapisane wierszami) jako COO
bool writeVectorFile(const char* path, const std::vector<float>& y);
bool writeMatrixFile(const char* path, int rows, int cols, const std::vector<float>& c);
