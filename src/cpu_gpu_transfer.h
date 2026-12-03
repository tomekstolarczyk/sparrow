#pragma once

#include <cstddef>
#include <vector>

#include "sparse_formats.h"

// przenoszenie danych miedzy CPU a GPU i kopie formatow rzadkich na GPU
// (te same tablice SoA co na CPU tylko w pamieci GPU)

struct DeviceCoo {
    int rows = 0;
    int cols = 0;
    int nnz = 0;
    int* row = nullptr;
    int* col = nullptr;
    float* val = nullptr;
};

struct DeviceCsr {
    int rows = 0;
    int cols = 0;
    int nnz = 0;
    int* row_ptr = nullptr;
    int* col = nullptr;
    float* val = nullptr;
};

struct DeviceCsc {
    int rows = 0;
    int cols = 0;
    int nnz = 0;
    int* col_ptr = nullptr;
    int* row = nullptr;
    float* val = nullptr;
};

// host -> device: alokuje pamiec GPU na cala tablice i ja tam kopiuje
int* copyToDevice(const std::vector<int>& host);
float* copyToDevice(const std::vector<float>& host);

// device -> host: kopiuje count elementow do host 
void copyToHost(const float* d_src, size_t count, std::vector<float>& host);
void copyToHost(const int* d_src, size_t count, std::vector<int>& host);

// kopiuje cala macierz na GPU, tablica po tablicy
DeviceCoo uploadCoo(const CooMatrix& coo);
DeviceCsr uploadCsr(const CsrMatrix& csr);
DeviceCsc uploadCsc(const CscMatrix& csc);
