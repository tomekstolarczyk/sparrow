#pragma once

#include <cusparse.h>

#include "cpu_gpu_transfer.h"

// C = A B biblioteka cuSPARSE (SpGEMM czyli rzadka razy rzadka), do porownania z naszym SpMM
// uwaga: C z cuSPARSE jest rzadkie (CSR), nasze jest geste

// wszystko czego potrzebuje cuSPARSE SpGEMM, trzymane miedzy uruchomieniami
struct CusparseSpgemm
{
    cusparseSpMatDescr_t a = nullptr;
    cusparseSpMatDescr_t b = nullptr;
    int rows = 0;  // wiersze C = wiersze A
    int cols = 0;  // kolumny C = kolumny B

    // wynik C w CSR, w pamieci GPU
    int* cRowPtr = nullptr;
    int* cCol = nullptr;
    float* cVal = nullptr;
    long long nnzC = 0; // niezera C

    // bufory robocze krokow 2 i 3
    void* buffer1 = nullptr;
    void* buffer2 = nullptr;
};

// raz przed pomiarem to co sie nie zmienia: opisy naszych A i B w CSR (bez kopiowania) i row_ptr macierzy C
CusparseSpgemm cusparseSpgemmSetup(const DeviceCsr& d_a, const DeviceCsr& d_b);

// cale C = A B, za kazdym razem od zera (wolane 20 razy w pomiarze), w 4 krokach:
// 1. opis C, o ktorym na poczatku nie wiadomo ile ma niezer
// 2. workEstimation: GPU szacuje prace
// 3. compute: GPU liczy C we wlasnym buforze, po tym zna liczbe niezer C
// 4. CPU pyta o liczbe niezer (tu jedyny raz czeka na GPU), alokuje col i val,
//    a copy przepisuje do nich wynik z bufora
void cusparseSpgemmRun(CusparseSpgemm& s);

// na koniec niszczymy opisy A i B (pamiec zwalnia freeAllDevice)
void cusparseSpgemmDestroy(CusparseSpgemm& s);
