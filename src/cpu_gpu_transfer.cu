#include "cpu_gpu_transfer.h"

#include "gpu_resources.h"

int* copyToDevice(const std::vector<int>& host)
{
    size_t bytes = host.size() * sizeof(int);
    int* d_array = static_cast<int*>(deviceAlloc(bytes));
    CUDA_CHECK(cudaMemcpy(d_array, host.data(), bytes, cudaMemcpyHostToDevice));
    return d_array;
}

float* copyToDevice(const std::vector<float>& host)
{
    size_t bytes = host.size() * sizeof(float);
    float* d_array = static_cast<float*>(deviceAlloc(bytes));
    CUDA_CHECK(cudaMemcpy(d_array, host.data(), bytes, cudaMemcpyHostToDevice));
    return d_array;
}

void copyToHost(const float* d_src, size_t count, std::vector<float>& host)
{
    host.resize(count); // cudaMemcpy dostaje tylko surowy wskaznik wiec rozmiar ustawiamy sami
    CUDA_CHECK(cudaMemcpy(host.data(), d_src, count * sizeof(float), cudaMemcpyDeviceToHost));
}

void copyToHost(const int* d_src, size_t count, std::vector<int>& host)
{
    host.resize(count);
    CUDA_CHECK(cudaMemcpy(host.data(), d_src, count * sizeof(int), cudaMemcpyDeviceToHost));
}

DeviceCoo uploadCoo(const CooMatrix& coo)
{
    DeviceCoo d_coo;
    d_coo.rows = coo.rows;
    d_coo.cols = coo.cols;
    d_coo.nnz = coo.nnz();
    d_coo.row = copyToDevice(coo.row);
    d_coo.col = copyToDevice(coo.col);
    d_coo.val = copyToDevice(coo.val);
    return d_coo;
}

DeviceCsr uploadCsr(const CsrMatrix& csr)
{
    DeviceCsr d_csr;
    d_csr.rows = csr.rows;
    d_csr.cols = csr.cols;
    d_csr.nnz = csr.nnz();
    d_csr.row_ptr = copyToDevice(csr.row_ptr);
    d_csr.col = copyToDevice(csr.col);
    d_csr.val = copyToDevice(csr.val);
    return d_csr;
}

DeviceCsc uploadCsc(const CscMatrix& csc)
{
    DeviceCsc d_csc;
    d_csc.rows = csc.rows;
    d_csc.cols = csc.cols;
    d_csc.nnz = csc.nnz();
    d_csc.col_ptr = copyToDevice(csc.col_ptr);
    d_csc.row = copyToDevice(csc.row);
    d_csc.val = copyToDevice(csc.val);
    return d_csc;
}
