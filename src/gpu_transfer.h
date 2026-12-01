#pragma once

#include <cstddef>
#include <vector>

#include "sparse_formats.h"

// Moving data between the host and the GPU, and the GPU copies of the sparse formats
// (the same SoA arrays as on the host, but in GPU memory).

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

// Host -> device: allocates GPU memory for the whole array and copies it there
int* copyToDevice(const std::vector<int>& host);
float* copyToDevice(const std::vector<float>& host);

// Device -> host: copies count floats into host (resized to count)
void copyToHost(const float* d_src, size_t count, std::vector<float>& host);
void copyToHost(const int* d_src, size_t count, std::vector<int>& host);

// Copy a whole matrix to the GPU, array by array
DeviceCoo uploadCoo(const CooMatrix& coo);
DeviceCsr uploadCsr(const CsrMatrix& csr);
DeviceCsc uploadCsc(const CscMatrix& csc);
