#include "spmv_gpu.h"

#include "cuda_check.h"

// threads in one block: 8 full warps of 32 threads 
static const int BLOCK_SIZE = 256;

// CSR scalar: one thread computes one row, with the same loop as spmv on CPU
__global__ void csrScalarKernel(int rows,
                                const int* __restrict__ row_ptr,
                                const int* __restrict__ col,
                                const float* __restrict__ val,
                                const float* __restrict__ x,
                                float* __restrict__ y)
{
    // global number of this thread = number of its row
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < rows)
    {
        float sum = 0.0f;
        for (int e = row_ptr[i]; e < row_ptr[i + 1]; e++)
        {
            sum += val[e] * x[col[e]];
        }
        y[i] = sum;
    }
}

void spmvCsrScalarGpu(const CsrMatrix& csr, const std::vector<float>& x, std::vector<float>& y)
{
    int rows = csr.rows;
    int nnz = csr.nnz();

    // sizes in bytes (cudaMalloc and cudaMemcpy count bytes, not elements)
    size_t rowPtrBytes = (rows + 1) * sizeof(int);
    size_t colBytes = nnz * sizeof(int);
    size_t valBytes = nnz * sizeof(float);
    size_t xBytes = csr.cols * sizeof(float);
    size_t yBytes = rows * sizeof(float);

    // 1. memory allocation on the GPU
    int* d_row_ptr = static_cast<int*>(deviceAlloc(rowPtrBytes));
    int* d_col = static_cast<int*>(deviceAlloc(colBytes));
    float* d_val = static_cast<float*>(deviceAlloc(valBytes));
    float* d_x = static_cast<float*>(deviceAlloc(xBytes));
    float* d_y = static_cast<float*>(deviceAlloc(yBytes));

    // 2. host -> device
    CUDA_CHECK(cudaMemcpy(d_row_ptr, csr.row_ptr.data(), rowPtrBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col, csr.col.data(), colBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_val, csr.val.data(), valBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), xBytes, cudaMemcpyHostToDevice));

    // 3. kernel
    int blocks = (rows + BLOCK_SIZE - 1) / BLOCK_SIZE;
    csrScalarKernel<<<blocks, BLOCK_SIZE>>>(rows, d_row_ptr, d_col, d_val, d_x, d_y);
    CUDA_CHECK(cudaGetLastError());      // errors of the launch itself 
    CUDA_CHECK(cudaDeviceSynchronize()); // waits for the kernel, reports errors from its run

    // 4. device -> host
    y.resize(rows);
    CUDA_CHECK(cudaMemcpy(y.data(), d_y, yBytes, cudaMemcpyDeviceToHost));

    // 5. free up the GPU memory 
    freeAllDevice();
}
