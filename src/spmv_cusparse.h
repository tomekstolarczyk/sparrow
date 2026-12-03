#pragma once

#include <cusparse.h>

#include "cpu_gpu_transfer.h"

// y = A x biblioteka cuSPARSE, do porownania z naszymi kernelami

// wszystko czego cuSPARSE potrzebuje do jednego SpMV: opisy A, x i y i bufor roboczy
struct CusparseSpmv
{
    cusparseSpMatDescr_t a = nullptr;
    cusparseDnVecDescr_t x = nullptr;
    cusparseDnVecDescr_t y = nullptr;
    void* buffer = nullptr;
};

// wszystko dziala w 4 krokach: 

// 1. opisujemy A, x i y: cuSPARSE dostaje wskazniki do NASZYCH tablic na GPU, bez kopiowania
// 2. pytamy ile pamieci roboczej potrzebuje i ja alokujemy (raz, poza pomiarem)
CusparseSpmv cusparseSpmvCoo(const DeviceCoo& d_coo, float* d_x, float* d_y);
CusparseSpmv cusparseSpmvCsr(const DeviceCsr& d_csr, float* d_x, float* d_y);
CusparseSpmv cusparseSpmvCsc(const DeviceCsc& d_csc, float* d_x, float* d_y);

// 3. cusparseSpMV liczy y = alpha * A x + beta * y, u nas alpha = 1 i beta = 0 czyli y = A x
void cusparseSpmvRun(const CusparseSpmv& s);

// 4. na koniec niszczymy opisy (pamiec zwalnia freeAllDevice)
void cusparseSpmvDestroy(CusparseSpmv& s);
