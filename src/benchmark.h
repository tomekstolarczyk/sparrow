#pragma once

#include <vector>

#include "sparse_formats.h"

// jedno uruchomienie dla SpMV albo SpMM
// zawsze w 5 etapach:
// 1. konwersje COO -> CSR i CSC na CPU
// 2. wynik i czas na CPU
// 3. kopiowanie na GPU, z czasem
// 4. pierwszy przebieg kazdego wariantu: rozgrzewka i sprawdzenie z CPU, potem kopiowanie wyniku z powrotem
// 5. pomiar: wiele przebiegow kazdego wariantu miedzy dwoma cudaEvent i tabela wynikow

// ktore kernele odpalamy
enum Format
{
    FORMAT_COO,
    FORMAT_CSR,
    FORMAT_CSC,
    FORMAT_ALL
};

// czas na zegarze CPU 
double cpuTimeMs();

// dla jednej macierzy: konwersje COO na CSR i CSC, wynik CPU, kopiowanie wszystkiego na GPU,
// sprawdzenie kazdego kernela wybranego formatu z CPU (rozgrzewka), potem pomiar
// kazdego kernela i wypisanie czasow i metryk. zwraca false jesli jakis kernel dal zly wynik
// yGpu: wynik ostatniego sprawdzonego kernela, skopiowany z GPU (main zapisuje go do pliku)
bool benchmarkSpmv(const CooMatrix& coo, const std::vector<float>& x, Format format, std::vector<float>& yGpu);
// analogicznie to samo dla C = A B (A i B rzadkie, C geste)
bool benchmarkSpmm(const CooMatrix& a, const CooMatrix& b, Format format, std::vector<float>& cGpu);
