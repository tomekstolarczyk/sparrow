#include "spmm_gpu.h"

#include <cstddef>

#include "gpu_resources.h"

// 8 full warps of 32 threads per block
static const int BLOCK_SIZE = 256;
static const int WARP_SIZE = 32;


// Binary search in a sorted array
__device__ int lowerBound(const int* __restrict__ sorted, int count, int value)
{
    int low = 0;
    int high = count; // the answer is always in low .. high
    while (low < high)
    {
        int middle = (low + high) / 2;
        if (sorted[middle] < value)
        {
            low = middle + 1;
        }
        else
        {
            high = middle;
        }
    }
    return low;
}

// COO: one warp per nonzero a_ik of A. 
__global__ void cooSpmmKernel(int nnzA, int nnzB, int p,
                              const int* __restrict__ aRow,
                              const int* __restrict__ aCol,
                              const float* __restrict__ aVal,
                              const int* __restrict__ bRow,
                              const int* __restrict__ bCol,
                              const float* __restrict__ bVal,
                              float* __restrict__ c)
{
    int thread = blockIdx.x * blockDim.x + threadIdx.x;
    int e = thread / WARP_SIZE;    // global number of this warp = position of its nonzero in A
    int lane = thread % WARP_SIZE; // number of this thread inside its warp (0..31)

    if (e < nnzA)
    {
        int i = aRow[e];
        int k = aCol[e];
        float aik = aVal[e];

        // COO has no row pointers, but B is sorted by row
        int start = lowerBound(bRow, nnzB, k);
        int end = lowerBound(bRow, nnzB, k + 1);

        // row i of C, shared with the other warps of row i of A
        float* cRow = c + static_cast<size_t>(i) * p;

        // the 32 threads read neighbouring nonzeros of row k of B (coalesced)
        for (int f = start + lane; f < end; f += WARP_SIZE)
        {
            atomicAdd(&cRow[bCol[f]], aik * bVal[f]);
        }
    }
}

void spmmCoo(const DeviceCoo& d_a, const DeviceCoo& d_b, float* d_c)
{
    int p = d_b.cols;

    // the kernel only adds to C, so C has to start from zero
    CUDA_CHECK(cudaMemset(d_c, 0, static_cast<size_t>(d_a.rows) * p * sizeof(float)));

    // A without nonzeros: C = 0 is already the result, and a launch with 0 blocks would be an error
    if (d_a.nnz == 0)
    {
        return;
    }

    // one warp per nonzero of A, so 8 nonzeros per block
    int nonzerosPerBlock = BLOCK_SIZE / WARP_SIZE;
    int blocks = (d_a.nnz + nonzerosPerBlock - 1) / nonzerosPerBlock;
    cooSpmmKernel<<<blocks, BLOCK_SIZE>>>(d_a.nnz, d_b.nnz, p,
                                          d_a.row, d_a.col, d_a.val,
                                          d_b.row, d_b.col, d_b.val,
                                          d_c);
    CUDA_CHECK(cudaGetLastError());
}

// CSR scalar: one thread computes one row i of C, with the same loops as spmmCpu.
__global__ void csrScalarSpmmKernel(int rows, int p,
                                    const int* __restrict__ aRowPtr,
                                    const int* __restrict__ aCol,
                                    const float* __restrict__ aVal,
                                    const int* __restrict__ bRowPtr,
                                    const int* __restrict__ bCol,
                                    const float* __restrict__ bVal,
                                    float* __restrict__ c)
{
    // global number of this thread = number of its row
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < rows)
    {
        float* cRow = c + static_cast<size_t>(i) * p;

        for (int e = aRowPtr[i]; e < aRowPtr[i + 1]; e++)
        {
            int k = aCol[e];
            float aik = aVal[e];
            for (int f = bRowPtr[k]; f < bRowPtr[k + 1]; f++)
            {
                cRow[bCol[f]] += aik * bVal[f];
            }
        }
    }
}

void spmmCsrScalar(const DeviceCsr& d_a, const DeviceCsr& d_b, float* d_c)
{
    int p = d_b.cols;

    // the kernel only adds to C, so C has to start from zero
    CUDA_CHECK(cudaMemset(d_c, 0, static_cast<size_t>(d_a.rows) * p * sizeof(float)));

    // one thread per row of A
    int blocks = (d_a.rows + BLOCK_SIZE - 1) / BLOCK_SIZE;
    csrScalarSpmmKernel<<<blocks, BLOCK_SIZE>>>(d_a.rows, p,
                                                d_a.row_ptr, d_a.col, d_a.val,
                                                d_b.row_ptr, d_b.col, d_b.val,
                                                d_c);
    CUDA_CHECK(cudaGetLastError());
}

// CSR vector: one warp computes one row i of C
__global__ void csrVectorSpmmKernel(int rows, int p,
                                    const int* __restrict__ aRowPtr,
                                    const int* __restrict__ aCol,
                                    const float* __restrict__ aVal,
                                    const int* __restrict__ bRowPtr,
                                    const int* __restrict__ bCol,
                                    const float* __restrict__ bVal,
                                    float* __restrict__ c)
{
    int thread = blockIdx.x * blockDim.x + threadIdx.x;
    int i = thread / WARP_SIZE;    // global number of this warp = number of its row
    int lane = thread % WARP_SIZE; // number of this thread inside its warp (0..31)

    if (i < rows)
    {
        // compute where the row i of C starts, only this warp writes to it 
        float* cRow = c + static_cast<size_t>(i) * p;

        for (int e = aRowPtr[i]; e < aRowPtr[i + 1]; e++)
        {
            // all 32 threads read the same a_ik (one read for the warp)
            int k = aCol[e];
            float aik = aVal[e];

            // the 32 threads read neighbouring nonzeros of row k of B (coalesced)
            for (int f = bRowPtr[k] + lane; f < bRowPtr[k + 1]; f += WARP_SIZE)
            {
                cRow[bCol[f]] += aik * bVal[f];
            }

            // The next a_ik can hit the same C[i][j] from a different thread,
            // so wait until the whole warp has finished this a_ik before starting the next one.
            __syncwarp();
        }
    }
}

void spmmCsrVector(const DeviceCsr& d_a, const DeviceCsr& d_b, float* d_c)
{
    int p = d_b.cols;

    // the kernel only adds to C, so C has to start from zero
    CUDA_CHECK(cudaMemset(d_c, 0, static_cast<size_t>(d_a.rows) * p * sizeof(float)));

    // one warp per row of A, so 256 / 32 = 8 rows per block
    int rowsPerBlock = BLOCK_SIZE / WARP_SIZE;
    int blocks = (d_a.rows + rowsPerBlock - 1) / rowsPerBlock;
    csrVectorSpmmKernel<<<blocks, BLOCK_SIZE>>>(d_a.rows, p,
                                                d_a.row_ptr, d_a.col, d_a.val,
                                                d_b.row_ptr, d_b.col, d_b.val,
                                                d_c);
    CUDA_CHECK(cudaGetLastError());
}

// CSC: one warp per nonzero b_kj of B 
__global__ void cscSpmmKernel(int nnzB, int p,
                              const int* __restrict__ aColPtr,
                              const int* __restrict__ aRow,
                              const float* __restrict__ aVal,
                              const int* __restrict__ bColPtr,
                              const int* __restrict__ bRow,
                              const float* __restrict__ bVal,
                              float* __restrict__ c)
{
    int thread = blockIdx.x * blockDim.x + threadIdx.x;
    int e = thread / WARP_SIZE;    // global number of this warp = position of its nonzero in B
    int lane = thread % WARP_SIZE; // number of this thread inside its warp (0..31)

    if (e < nnzB)
    {
        // CSC does not store the column of a nonzero, only where every column starts:
        // e is in column j if bColPtr[j] <= e < bColPtr[j+1], so j = (first start > e) - 1
        int j = lowerBound(bColPtr, p + 1, e + 1) - 1;
        int k = bRow[e];
        float bkj = bVal[e];

        // the 32 threads read neighbouring nonzeros of column k of A (coalesced),
        // but write to rows far apart in C (p floats between them)
        for (int f = aColPtr[k] + lane; f < aColPtr[k + 1]; f += WARP_SIZE)
        {
            atomicAdd(&c[static_cast<size_t>(aRow[f]) * p + j], aVal[f] * bkj);
        }
    }
}

void spmmCsc(const DeviceCsc& d_a, const DeviceCsc& d_b, float* d_c)
{
    int p = d_b.cols;

    // the kernel only adds to C, so C has to start from zero
    CUDA_CHECK(cudaMemset(d_c, 0, static_cast<size_t>(d_a.rows) * p * sizeof(float)));

    // B without nonzeros: C = 0 is already the result, and a launch with 0 blocks would be an error
    if (d_b.nnz == 0)
    {
        return;
    }

    // one warp per nonzero of B, so 8 nonzeros per block
    int nonzerosPerBlock = BLOCK_SIZE / WARP_SIZE;
    int blocks = (d_b.nnz + nonzerosPerBlock - 1) / nonzerosPerBlock;
    cscSpmmKernel<<<blocks, BLOCK_SIZE>>>(d_b.nnz, p,
                                          d_a.col_ptr, d_a.row, d_a.val,
                                          d_b.col_ptr, d_b.row, d_b.val,
                                          d_c);
    CUDA_CHECK(cudaGetLastError());
}
