#include "spmm_gpu.h"

#include <cstddef>

#include "cuda_check.h"

// 8 full warps of 32 threads per block
static const int BLOCK_SIZE = 256;
static const int WARP_SIZE = 32;


// CSR: one warp computes one row i of C
__global__ void csrSpmmKernel(int rows, int p,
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
        // computere where the row i of C starts, only this warp writes to it 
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

void spmmCsr(const DeviceCsr& d_a, const DeviceCsr& d_b, float* d_c)
{
    int p = d_b.cols;

    // the kernel only adds to C, so C has to start from zero
    CUDA_CHECK(cudaMemset(d_c, 0, static_cast<size_t>(d_a.rows) * p * sizeof(float)));

    // one warp per row of A, so 256 / 32 = 8 rows per block
    int rowsPerBlock = BLOCK_SIZE / WARP_SIZE;
    int blocks = (d_a.rows + rowsPerBlock - 1) / rowsPerBlock;
    csrSpmmKernel<<<blocks, BLOCK_SIZE>>>(d_a.rows, p,
                                          d_a.row_ptr, d_a.col, d_a.val,
                                          d_b.row_ptr, d_b.col, d_b.val,
                                          d_c);
    CUDA_CHECK(cudaGetLastError());
}
