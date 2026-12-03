#include "spmv_gpu.h"

#include "gpu_resources.h"


static const int BLOCK_SIZE = 256;
static const int WARP_SIZE = 32; 
static const unsigned FULL_MASK = 0xffffffffu; // maska do shuffle: wszystkie 32 watki warpu


// COO: watek na niezero, wszystkie niezera wiersza i dodaja do tego samego y[i]
__global__ void cooKernel(int nnz,
                          const int* __restrict__ row,
                          const int* __restrict__ col,
                          const float* __restrict__ val,
                          const float* __restrict__ x,
                          float* __restrict__ y)
{
    // globalny numer watku = pozycja jego niezera w row/col/val
    int e = blockIdx.x * blockDim.x + threadIdx.x;

    if (e < nnz)
    {
        atomicAdd(&y[row[e]], val[e] * x[col[e]]);
    }
}

void spmvCoo(const DeviceCoo& d_coo, const float* d_x, float* d_y)
{
    // kernel tylko dodaje do y wiec y musi zaczynac od zera
    CUDA_CHECK(cudaMemset(d_y, 0, d_coo.rows * sizeof(float)));

    // brak niezer: y = 0 to juz wynik
    if (d_coo.nnz == 0)
    {
        return;
    }

    int blocks = (d_coo.nnz + BLOCK_SIZE - 1) / BLOCK_SIZE;
    cooKernel<<<blocks, BLOCK_SIZE>>>(d_coo.nnz, d_coo.row, d_coo.col, d_coo.val, d_x, d_y);
    CUDA_CHECK(cudaGetLastError());
}

// CSR scalar: jeden watek liczy jeden wiersz, ta sama petla co SpMV na CPU
__global__ void csrScalarKernel(int rows,
                                const int* __restrict__ row_ptr,
                                const int* __restrict__ col,
                                const float* __restrict__ val,
                                const float* __restrict__ x,
                                float* __restrict__ y)
{
    // globalny numer watku = numer jego wiersza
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
    int blocks = (d_csr.rows + BLOCK_SIZE - 1) / BLOCK_SIZE;
    csrScalarKernel<<<blocks, BLOCK_SIZE>>>(d_csr.rows, d_csr.row_ptr, d_csr.col, d_csr.val, d_x, d_y);
    CUDA_CHECK(cudaGetLastError());
}


// CSR vector: warp liczy jeden wiersz. w kazdym kroku warp czyta naraz 32 sasiednie niezera wiersza,
// a na koncu 32 sumy czesciowe sa dodawane
__global__ void csrVectorKernel(int rows,
                                const int* __restrict__ row_ptr,
                                const int* __restrict__ col,
                                const float* __restrict__ val,
                                const float* __restrict__ x,
                                float* __restrict__ y)
{
    // globalny numer warpu = numer jego wiersza, liczony z numeru bloku i numeru warpu w bloku
    // (globalny numer watku jest 32 razy wiekszy i przy ponad 67M wierszy nie miescilby sie w int)
    int i = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE; // numer watku w warpie (0..31)

    if (i < rows)
    {
        // 1. watek l bierze niezera l, l+32, l+64, ... wiersza
        float sum = 0.0f;
        for (int e = row_ptr[i] + lane; e < row_ptr[i + 1]; e += WARP_SIZE)
        {
            sum += val[e] * x[col[e]];
        }

        // 2. dodajemy 32 sumy czesciowe w 5 krokach (offset 16, 8, 4, 2, 1), suma calego wiersza konczy w watku 0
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
    int rowsPerBlock = BLOCK_SIZE / WARP_SIZE;
    int blocks = (d_csr.rows + rowsPerBlock - 1) / rowsPerBlock;
    csrVectorKernel<<<blocks, BLOCK_SIZE>>>(d_csr.rows, d_csr.row_ptr, d_csr.col, d_csr.val, d_x, d_y);
    CUDA_CHECK(cudaGetLastError());
}

// CSC: watek na kolumne
__global__ void cscKernel(int cols,
                          const int* __restrict__ col_ptr,
                          const int* __restrict__ row,
                          const float* __restrict__ val,
                          const float* __restrict__ x,
                          float* __restrict__ y)
{
    // globalny numer watku = numer jego kolumny
    int c = blockIdx.x * blockDim.x + threadIdx.x;

    if (c < cols)
    {
        float xc = x[c]; // cala kolumna jest mnozona przez to samo x[c]
        for (int e = col_ptr[c]; e < col_ptr[c + 1]; e++)
        {
            atomicAdd(&y[row[e]], val[e] * xc);
        }
    }
}

void spmvCsc(const DeviceCsc& d_csc, const float* d_x, float* d_y)
{
    // kernel tylko dodaje do y wiec y musi zaczynac od zera
    CUDA_CHECK(cudaMemset(d_y, 0, d_csc.rows * sizeof(float)));

    int blocks = (d_csc.cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
    cscKernel<<<blocks, BLOCK_SIZE>>>(d_csc.cols, d_csc.col_ptr, d_csc.row, d_csc.val, d_x, d_y);
    CUDA_CHECK(cudaGetLastError());
}
