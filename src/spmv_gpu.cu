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

void spmvCooGpu(const CooMatrix& coo, const std::vector<float>& x, std::vector<float>& y)
{
    int rows = coo.rows;
    int nnz = coo.nnz();

    // sizes in bytes
    size_t indexBytes = nnz * sizeof(int); // row and col
    size_t valBytes = nnz * sizeof(float);
    size_t xBytes = coo.cols * sizeof(float);
    size_t yBytes = rows * sizeof(float);

    // 1. memory allocation on the GPU
    int* d_row = static_cast<int*>(deviceAlloc(indexBytes));
    int* d_col = static_cast<int*>(deviceAlloc(indexBytes));
    float* d_val = static_cast<float*>(deviceAlloc(valBytes));
    float* d_x = static_cast<float*>(deviceAlloc(xBytes));
    float* d_y = static_cast<float*>(deviceAlloc(yBytes));

    // 2. host -> device
    CUDA_CHECK(cudaMemcpy(d_row, coo.row.data(), indexBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col, coo.col.data(), indexBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_val, coo.val.data(), valBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), xBytes, cudaMemcpyHostToDevice));

    // 3. the kernel only adds to y, so y has to start from zero
    CUDA_CHECK(cudaMemset(d_y, 0, yBytes));

    // 4. kernel: one thread per nonzero
    int blocks = (nnz + BLOCK_SIZE - 1) / BLOCK_SIZE;
    cooKernel<<<blocks, BLOCK_SIZE>>>(nnz, d_row, d_col, d_val, d_x, d_y);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 5. device -> host
    y.resize(rows); // cudaMemcpy only gets a raw pointer
    CUDA_CHECK(cudaMemcpy(y.data(), d_y, yBytes, cudaMemcpyDeviceToHost));

    // 6. free up the GPU memory
    freeAllDevice();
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

void spmvCsrScalarGpu(const CsrMatrix& csr, const std::vector<float>& x, std::vector<float>& y)
{
    int rows = csr.rows;
    int nnz = csr.nnz();

    // sizes in bytes 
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

void spmvCsrVectorGpu(const CsrMatrix& csr, const std::vector<float>& x, std::vector<float>& y)
{
    int rows = csr.rows;
    int nnz = csr.nnz();

    // sizes in bytes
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

    // 3. kernel: one warp per row, so 256 / 32 = 8 rows per block
    int rowsPerBlock = BLOCK_SIZE / WARP_SIZE;
    int blocks = (rows + rowsPerBlock - 1) / rowsPerBlock;
    csrVectorKernel<<<blocks, BLOCK_SIZE>>>(rows, d_row_ptr, d_col, d_val, d_x, d_y);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 4. device -> host
    y.resize(rows);
    CUDA_CHECK(cudaMemcpy(y.data(), d_y, yBytes, cudaMemcpyDeviceToHost));

    // 5. free up the GPU memory
    freeAllDevice();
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

void spmvCscGpu(const CscMatrix& csc, const std::vector<float>& x, std::vector<float>& y)
{
    int rows = csc.rows;
    int cols = csc.cols;
    int nnz = csc.nnz();

    // sizes in bytes
    size_t colPtrBytes = (cols + 1) * sizeof(int);
    size_t rowBytes = nnz * sizeof(int);
    size_t valBytes = nnz * sizeof(float);
    size_t xBytes = cols * sizeof(float);
    size_t yBytes = rows * sizeof(float);

    // 1. memory allocation on the GPU
    int* d_col_ptr = static_cast<int*>(deviceAlloc(colPtrBytes));
    int* d_row = static_cast<int*>(deviceAlloc(rowBytes));
    float* d_val = static_cast<float*>(deviceAlloc(valBytes));
    float* d_x = static_cast<float*>(deviceAlloc(xBytes));
    float* d_y = static_cast<float*>(deviceAlloc(yBytes));

    // 2. host -> device
    CUDA_CHECK(cudaMemcpy(d_col_ptr, csc.col_ptr.data(), colPtrBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_row, csc.row.data(), rowBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_val, csc.val.data(), valBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), xBytes, cudaMemcpyHostToDevice));

    // 3. the kernel only adds to y, so y has to start from zero
    CUDA_CHECK(cudaMemset(d_y, 0, yBytes));

    // 4. kernel: one thread per column
    int blocks = (cols + BLOCK_SIZE - 1) / BLOCK_SIZE;
    cscKernel<<<blocks, BLOCK_SIZE>>>(cols, d_col_ptr, d_row, d_val, d_x, d_y);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 5. device -> host
    y.resize(rows);
    CUDA_CHECK(cudaMemcpy(y.data(), d_y, yBytes, cudaMemcpyDeviceToHost));

    // 6. free up the GPU memory
    freeAllDevice();
}
