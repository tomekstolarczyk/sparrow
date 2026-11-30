#include "spmv_gpu.h"

#include "cuda_check.h"

// threads in one block: 8 full warps of 32 threads 
static const int BLOCK_SIZE = 256;

static const int WARP_SIZE = 32; 
static const unsigned FULL_MASK = 0xffffffffu; // mask for warp shuffles


// COO: one thread per nonzero, all nonzeros of row i add to the same y[i]
__global__ void cooKernel(int nnz,
                          const int* __restrict__ row,
                          const int* __restrict__ col,
                          const float* __restrict__ val,
                          const float* __restrict__ x,
                          float* __restrict__ y)
{
    // global number of this thread = position of its nonzero in row/col/val
    int e = blockIdx.x * blockDim.x + threadIdx.x;

    if (e < nnz)
    {
        atomicAdd(&y[row[e]], val[e] * x[col[e]]);
    }
}

void spmvCoo(const DeviceCoo& d_coo, const float* d_x, float* d_y)
{
    // the kernel only adds to y, so y has to start from zero
    CUDA_CHECK(cudaMemset(d_y, 0, d_coo.rows * sizeof(float)));

    // no nonzeros: y = 0 is already the result, and a launch with 0 blocks would be an error
    if (d_coo.nnz == 0)
    {
        return;
    }

    // one thread per nonzero
    int blocks = (d_coo.nnz + BLOCK_SIZE - 1) / BLOCK_SIZE;
    cooKernel<<<blocks, BLOCK_SIZE>>>(d_coo.nnz, d_coo.row, d_coo.col, d_coo.val, d_x, d_y);
    CUDA_CHECK(cudaGetLastError());
}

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

void spmvCsrScalar(const DeviceCsr& d_csr, const float* d_x, float* d_y)
{
    // one thread per row
    int blocks = (d_csr.rows + BLOCK_SIZE - 1) / BLOCK_SIZE;
    csrScalarKernel<<<blocks, BLOCK_SIZE>>>(d_csr.rows, d_csr.row_ptr, d_csr.col, d_csr.val, d_x, d_y);
    CUDA_CHECK(cudaGetLastError());
}


// CSR vector: one warp computes one row. In every step the warp reads
// 32 neighbouring nonzeros of the row at once, then the 32 partial sums are added up.
__global__ void csrVectorKernel(int rows,
                                const int* __restrict__ row_ptr,
                                const int* __restrict__ col,
                                const float* __restrict__ val,
                                const float* __restrict__ x,
                                float* __restrict__ y)
{
    int thread = blockIdx.x * blockDim.x + threadIdx.x;
    int i = thread / WARP_SIZE;    // global number of this warp = number of its row
    int lane = thread % WARP_SIZE; // number of this thread inside its warp (0..31)

    if (i < rows)
    {
        // 1. thread l takes nonzeros l, l+32, l+64, ... of the row
        float sum = 0.0f;
        for (int e = row_ptr[i] + lane; e < row_ptr[i + 1]; e += WARP_SIZE)
        {
            sum += val[e] * x[col[e]];
        }

        // 2. add up the 32 partial sums in 5 steps (offset 16, 8, 4, 2, 1)
        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
        {
            sum += __shfl_down_sync(FULL_MASK, sum, offset);
        }

        if (lane == 0)
        {
            y[i] = sum;
        }
    }
}

void spmvCsrVector(const DeviceCsr& d_csr, const float* d_x, float* d_y)
{
    // one warp per row, so 256 / 32 = 8 rows per block
    int rowsPerBlock = BLOCK_SIZE / WARP_SIZE;
    int blocks = (d_csr.rows + rowsPerBlock - 1) / rowsPerBlock;
    csrVectorKernel<<<blocks, BLOCK_SIZE>>>(d_csr.rows, d_csr.row_ptr, d_csr.col, d_csr.val, d_x, d_y);
    CUDA_CHECK(cudaGetLastError());
}

// CSC: one thread per column. 
__global__ void cscKernel(int cols,
                          const int* __restrict__ col_ptr,
                          const int* __restrict__ row,
                          const float* __restrict__ val,
                          const float* __restrict__ x,
                          float* __restrict__ y)
{
    // global number of this thread = number of its column
    int c = blockIdx.x * blockDim.x + threadIdx.x;

    if (c < cols)
    {
        float xc = x[c]; // the whole column is multiplied by the same x[c]
        for (int e = col_ptr[c]; e < col_ptr[c + 1]; e++)
        {
            atomicAdd(&y[row[e]], val[e] * xc);
        }
    }
}

void spmvCsc(const DeviceCsc& d_csc, const float* d_x, float* d_y)
{
    // the kernel only adds to y, so y has to start from zero
    CUDA_CHECK(cudaMemset(d_y, 0, d_csc.rows * sizeof(float)));

    // one thread per column
    int blocks = (d_csc.cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
    cscKernel<<<blocks, BLOCK_SIZE>>>(d_csc.cols, d_csc.col_ptr, d_csc.row, d_csc.val, d_x, d_y);
    CUDA_CHECK(cudaGetLastError());
}
