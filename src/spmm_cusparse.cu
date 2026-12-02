#include "spmm_cusparse.h"

#include <cstddef>
#include <cstdint>

#include "gpu_resources.h"

// C = alpha * A B + beta * C; we want C = A B
static const float ALPHA = 1.0f;
static const float BETA = 0.0f;
static const cusparseOperation_t OP = CUSPARSE_OPERATION_NON_TRANSPOSE;

// Describes one of our CSR matrices for cuSPARSE (pointers only, no copy)
static cusparseSpMatDescr_t describeCsr(const DeviceCsr& d_csr)
{
    cusparseSpMatDescr_t descr = nullptr;
    CUSPARSE_CHECK(cusparseCreateCsr(&descr, d_csr.rows, d_csr.cols, d_csr.nnz,
                                     d_csr.row_ptr, d_csr.col, d_csr.val,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    return descr;
}

// Makes sure a work buffer has at least `needed` bytes (allocates only when it grows)
static void ensureBuffer(void*& buffer, size_t& bytes, size_t needed)
{
    if (needed > bytes)
    {
        buffer = deviceAlloc(needed);
        bytes = needed;
    }
}

CusparseSpgemm cusparseSpgemmSetup(const DeviceCsr& d_a, const DeviceCsr& d_b)
{
    CusparseSpgemm s;
    s.a = describeCsr(d_a);
    s.b = describeCsr(d_b);
    s.rows = d_a.rows;
    s.cols = d_b.cols;
    s.cRowPtr = static_cast<int*>(deviceAlloc((s.rows + 1) * sizeof(int)));
    return s;
}

void cusparseSpgemmRun(CusparseSpgemm& s)
{
    cusparseHandle_t handle = cusparseHandle();

    // C: known size, nonzeros not known yet (only the row pointers are given)
    cusparseSpMatDescr_t c = nullptr;
    CUSPARSE_CHECK(cusparseCreateCsr(&c, s.rows, s.cols, 0, s.cRowPtr, nullptr, nullptr,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    cusparseSpGEMMDescr_t spgemm = nullptr;
    CUSPARSE_CHECK(cusparseSpGEMM_createDescr(&spgemm));

    // pass 1, estimation: the first call only asks for the buffer size, the second one works
    size_t needed = 0;
    CUSPARSE_CHECK(cusparseSpGEMM_workEstimation(handle, OP, OP, &ALPHA, s.a, s.b, &BETA, c,
                                                 CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, spgemm,
                                                 &needed, nullptr));
    ensureBuffer(s.buffer1, s.buffer1Bytes, needed);
    CUSPARSE_CHECK(cusparseSpGEMM_workEstimation(handle, OP, OP, &ALPHA, s.a, s.b, &BETA, c,
                                                 CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, spgemm,
                                                 &needed, s.buffer1));

    // pass 2, computation: the same two calls
    needed = 0;
    CUSPARSE_CHECK(cusparseSpGEMM_compute(handle, OP, OP, &ALPHA, s.a, s.b, &BETA, c,
                                          CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, spgemm,
                                          &needed, nullptr));
    ensureBuffer(s.buffer2, s.buffer2Bytes, needed);
    CUSPARSE_CHECK(cusparseSpGEMM_compute(handle, OP, OP, &ALPHA, s.a, s.b, &BETA, c,
                                          CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, spgemm,
                                          &needed, s.buffer2));

    // now cuSPARSE knows nnz(C): allocate col and val (the first time) and copy the result into them
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t nnz = 0;
    CUSPARSE_CHECK(cusparseSpMatGetSize(c, &rows, &cols, &nnz));
    s.nnzC = nnz;
    if (s.nnzC > s.capacity)
    {
        s.cCol = static_cast<int*>(deviceAlloc(s.nnzC * sizeof(int)));
        s.cVal = static_cast<float*>(deviceAlloc(s.nnzC * sizeof(float)));
        s.capacity = s.nnzC;
    }
    CUSPARSE_CHECK(cusparseCsrSetPointers(c, s.cRowPtr, s.cCol, s.cVal));
    CUSPARSE_CHECK(cusparseSpGEMM_copy(handle, OP, OP, &ALPHA, s.a, s.b, &BETA, c,
                                       CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, spgemm));

    CUSPARSE_CHECK(cusparseSpGEMM_destroyDescr(spgemm));
    CUSPARSE_CHECK(cusparseDestroySpMat(c));
}

void cusparseSpgemmDestroy(CusparseSpgemm& s)
{
    CUSPARSE_CHECK(cusparseDestroySpMat(s.a));
    CUSPARSE_CHECK(cusparseDestroySpMat(s.b));
    s.a = nullptr;
    s.b = nullptr;
}
