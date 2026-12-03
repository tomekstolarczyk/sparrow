#pragma once

#include "cpu_gpu_transfer.h"

// y = A x na GPU

// A, x i y sa juz w pamieci GPU (skopiowane raz, wczesniej)

// te funkcje tylko uruchamiaja kernel i nie czekaja az skonczy, czeka ten kto je wola

// COO: watek na niezero, atomicAdd
void spmvCoo(const DeviceCoo& d_coo, const float* d_x, float* d_y);

// CSR scalar: watek na wiersz
void spmvCsrScalar(const DeviceCsr& d_csr, const float* d_x, float* d_y);

// CSR vector: warp na wiersz, suma przez shuffle
void spmvCsrVector(const DeviceCsr& d_csr, const float* d_x, float* d_y);

// CSC: watek na kolumne, atomicAdd
void spmvCsc(const DeviceCsc& d_csc, const float* d_x, float* d_y);
