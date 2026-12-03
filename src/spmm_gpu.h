#pragma once

#include "cpu_gpu_transfer.h"

// C = A B na GPU, A i B rzadkie w tym samym formacie, C geste i zapisane wierszami
// (C[i][j] lezy w c[i * B.cols + j])

// A, B i C sa juz w pamieci GPU (C zaalokowane na A.rows * B.cols floatow)

// jak w spmv_gpu.h te funkcje tylko zeruja C i uruchamiaja kernel, czeka ten kto je wola

// te same cztery warianty co w SpMV, ale jednostka pracy niesie teraz caly rzadki wiersz
// (albo kolumne) drugiej macierzy, wiec tam gdzie w SpMV byl watek tu jest warp

// COO: warp na niezero a_ik macierzy A
void spmmCoo(const DeviceCoo& d_a, const DeviceCoo& d_b, float* d_c);

// CSR scalar: watek na wiersz i macierzy A (petle z CPU w kernelu)
void spmmCsrScalar(const DeviceCsr& d_a, const DeviceCsr& d_b, float* d_c);

// CSR vector: warp na wiersz i macierzy A, 32 watki dziela sie wierszami B
void spmmCsrVector(const DeviceCsr& d_a, const DeviceCsr& d_b, float* d_c);

// CSC: warp na niezero b_kj macierzy B
void spmmCsc(const DeviceCsc& d_a, const DeviceCsc& d_b, float* d_c);
