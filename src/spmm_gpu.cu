#include "spmm_gpu.h"

#include <cstddef>

#include "gpu_resources.h"

static const int BLOCK_SIZE = 256;
static const int WARP_SIZE = 32;


// wyszukiwanie binarne w posortowanej tablicy: pierwsza pozycja na ktorej sorted[pozycja] >= value
__device__ int binarySearch(const int* __restrict__ sorted, int count, int value)
{
    int low = 0;
    int high = count; 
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

// COO: warp na niezero macierzy A
__global__ void cooSpmmKernel(int nnzA, int nnzB, int p,
                              const int* __restrict__ aRow,
                              const int* __restrict__ aCol,
                              const float* __restrict__ aVal,
                              const int* __restrict__ bRow,
                              const int* __restrict__ bCol,
                              const float* __restrict__ bVal,
                              float* __restrict__ c)
{
    // globalny numer warpu = pozycja jego niezera w A, liczony z numeru bloku i numeru warpu w bloku
    // (globalny numer watku jest 32 razy wiekszy i przy ponad 67M niezer nie miescilby sie w int)
    int e = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE; // numer watku w warpie (0..31)

    if (e < nnzA)
    {
        int i = aRow[e];
        int k = aCol[e];
        float aik = aVal[e];

        // COO nie ma row_ptr ale B jest posortowane po wierszach, wiec wiersz k szukamy binarnie:
        // od pierwszej pozycji z wierszem >= k do pierwszej z wierszem >= k+1
        int start = binarySearch(bRow, nnzB, k);
        int end = binarySearch(bRow, nnzB, k + 1);

        // wiersz i macierzy C, pisza do niego tez inne warpy wiec atomicAdd
        float* cRow = c + static_cast<size_t>(i) * p;

        // 32 watki czytaja sasiednie niezera wiersza k macierzy B (coalescing)
        for (int f = start + lane; f < end; f += WARP_SIZE)
        {
            atomicAdd(&cRow[bCol[f]], aik * bVal[f]);
        }
    }
}

void spmmCoo(const DeviceCoo& d_a, const DeviceCoo& d_b, float* d_c)
{
    int p = d_b.cols;

    // kernel tylko dodaje do C wiec C musi zaczynac od zera
    CUDA_CHECK(cudaMemset(d_c, 0, static_cast<size_t>(d_a.rows) * p * sizeof(float)));

    // A bez niezer: C = 0 to juz wynik, a kernel z 0 blokow bylby bledem
    if (d_a.nnz == 0)
    {
        return;
    }

    int nonzerosPerBlock = BLOCK_SIZE / WARP_SIZE;
    int blocks = (d_a.nnz + nonzerosPerBlock - 1) / nonzerosPerBlock;
    cooSpmmKernel<<<blocks, BLOCK_SIZE>>>(d_a.nnz, d_b.nnz, p,
                                          d_a.row, d_a.col, d_a.val,
                                          d_b.row, d_b.col, d_b.val,
                                          d_c);
    CUDA_CHECK(cudaGetLastError());
}

// CSR scalar: watek liczy jeden wiersz i macierzy C, te same petle co spmmCpu
__global__ void csrScalarSpmmKernel(int rows, int p,
                                    const int* __restrict__ aRowPtr,
                                    const int* __restrict__ aCol,
                                    const float* __restrict__ aVal,
                                    const int* __restrict__ bRowPtr,
                                    const int* __restrict__ bCol,
                                    const float* __restrict__ bVal,
                                    float* __restrict__ c)
{
    // globalny numer watku = numer jego wiersza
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

    // kernel tylko dodaje do C wiec C musi zaczynac od zera
    CUDA_CHECK(cudaMemset(d_c, 0, static_cast<size_t>(d_a.rows) * p * sizeof(float)));

    int blocks = (d_a.rows + BLOCK_SIZE - 1) / BLOCK_SIZE;
    csrScalarSpmmKernel<<<blocks, BLOCK_SIZE>>>(d_a.rows, p,
                                                d_a.row_ptr, d_a.col, d_a.val,
                                                d_b.row_ptr, d_b.col, d_b.val,
                                                d_c);
    CUDA_CHECK(cudaGetLastError());
}

// CSR vector: warp liczy jeden wiersz i macierzy C
__global__ void csrVectorSpmmKernel(int rows, int p,
                                    const int* __restrict__ aRowPtr,
                                    const int* __restrict__ aCol,
                                    const float* __restrict__ aVal,
                                    const int* __restrict__ bRowPtr,
                                    const int* __restrict__ bCol,
                                    const float* __restrict__ bVal,
                                    float* __restrict__ c)
{
    // globalny numer warpu = numer jego wiersza (liczony jak w COO wyzej)
    int i = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE; // numer watku w warpie (0..31)

    if (i < rows)
    {
        // poczatek wiersza i macierzy C, pisze do niego tylko ten warp wiec bez atomicAdd
        float* cRow = c + static_cast<size_t>(i) * p;

        for (int e = aRowPtr[i]; e < aRowPtr[i + 1]; e++)
        {
            // wszystkie 32 watki czytaja to samo a_ik (jeden odczyt na warp)
            int k = aCol[e];
            float aik = aVal[e];

            // 32 watki czytaja sasiednie niezera wiersza k macierzy B (coalescing)
            for (int f = bRowPtr[k] + lane; f < bRowPtr[k + 1]; f += WARP_SIZE)
            {
                cRow[bCol[f]] += aik * bVal[f];
            }

            // nastepne a_ik moze trafic w to samo C[i][j] z innego watku, wiec
            // czekamy az caly warp skonczy to a_ik zanim zacznie nastepne
            __syncwarp();
        }
    }
}

void spmmCsrVector(const DeviceCsr& d_a, const DeviceCsr& d_b, float* d_c)
{
    int p = d_b.cols;

    CUDA_CHECK(cudaMemset(d_c, 0, static_cast<size_t>(d_a.rows) * p * sizeof(float)));

    int rowsPerBlock = BLOCK_SIZE / WARP_SIZE;
    int blocks = (d_a.rows + rowsPerBlock - 1) / rowsPerBlock;
    csrVectorSpmmKernel<<<blocks, BLOCK_SIZE>>>(d_a.rows, p,
                                                d_a.row_ptr, d_a.col, d_a.val,
                                                d_b.row_ptr, d_b.col, d_b.val,
                                                d_c);
    CUDA_CHECK(cudaGetLastError());
}

// CSC: warp na niezero b_kj macierzy B
__global__ void cscSpmmKernel(int nnzB, int p,
                              const int* __restrict__ aColPtr,
                              const int* __restrict__ aRow,
                              const float* __restrict__ aVal,
                              const int* __restrict__ bColPtr,
                              const int* __restrict__ bRow,
                              const float* __restrict__ bVal,
                              float* __restrict__ c)
{
    // globalny numer warpu = pozycja jego niezera w B (liczony jak w COO wyzej)
    int e = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE; // numer watku w warpie (0..31)

    if (e < nnzB)
    {
        // CSC nie trzyma kolumny niezera, tylko gdzie zaczyna sie kazda kolumna:
        // e jest w kolumnie j gdy bColPtr[j] <= e < bColPtr[j+1], wiec j = (pierwszy start > e) - 1
        int j = binarySearch(bColPtr, p + 1, e + 1) - 1;
        int k = bRow[e];
        float bkj = bVal[e];

        // 32 watki czytaja sasiednie niezera kolumny k macierzy A (coalescing),
        // ale pisza do odleglych wierszy C, inne warpy tez, wiec atomicAdd
        for (int f = aColPtr[k] + lane; f < aColPtr[k + 1]; f += WARP_SIZE)
        {
            atomicAdd(&c[static_cast<size_t>(aRow[f]) * p + j], aVal[f] * bkj);
        }
    }
}

void spmmCsc(const DeviceCsc& d_a, const DeviceCsc& d_b, float* d_c)
{
    int p = d_b.cols;

    CUDA_CHECK(cudaMemset(d_c, 0, static_cast<size_t>(d_a.rows) * p * sizeof(float)));

    // B bez niezer: C = 0 to juz wynik
    if (d_b.nnz == 0)
    {
        return;
    }

    // warp na niezero B czyli 8 niezer na blok
    int nonzerosPerBlock = BLOCK_SIZE / WARP_SIZE;
    int blocks = (d_b.nnz + nonzerosPerBlock - 1) / nonzerosPerBlock;
    cscSpmmKernel<<<blocks, BLOCK_SIZE>>>(d_b.nnz, p,
                                          d_a.col_ptr, d_a.row, d_a.val,
                                          d_b.col_ptr, d_b.row, d_b.val,
                                          d_c);
    CUDA_CHECK(cudaGetLastError());
}
