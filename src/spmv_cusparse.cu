#include "spmv_cusparse.h"

#include <cstddef>

#include "gpu_resources.h"

// y = alpha * A x + beta * y; we want y = A x
static const float ALPHA = 1.0f;
static const float BETA = 0.0f;

// The part common to all formats: descriptions of x and y, and the work buffer
static void finishSetup(CusparseSpmv& s, int rows, int cols, float* d_x, float* d_y)
{
    CUSPARSE_CHECK(cusparseCreateDnVec(&s.x, cols, d_x, CUDA_R_32F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&s.y, rows, d_y, CUDA_R_32F));

    // cuSPARSE says how much GPU memory it needs for its work, we allocate it
    size_t bufferBytes = 0;
    CUSPARSE_CHECK(cusparseSpMV_bufferSize(cusparseHandle(), CUSPARSE_OPERATION_NON_TRANSPOSE,
                                           &ALPHA, s.a, s.x, &BETA, s.y, CUDA_R_32F,
                                           CUSPARSE_SPMV_ALG_DEFAULT, &bufferBytes));
    if (bufferBytes > 0)
    {
        s.buffer = deviceAlloc(bufferBytes);
    }
}

CusparseSpmv cusparseSpmvCoo(const DeviceCoo& d_coo, float* d_x, float* d_y)
{
    CusparseSpmv s;
    CUSPARSE_CHECK(cusparseCreateCoo(&s.a, d_coo.rows, d_coo.cols, d_coo.nnz,
                                     d_coo.row, d_coo.col, d_coo.val,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    finishSetup(s, d_coo.rows, d_coo.cols, d_x, d_y);
    return s;
}

CusparseSpmv cusparseSpmvCsr(const DeviceCsr& d_csr, float* d_x, float* d_y)
{
    CusparseSpmv s;
    CUSPARSE_CHECK(cusparseCreateCsr(&s.a, d_csr.rows, d_csr.cols, d_csr.nnz,
                                     d_csr.row_ptr, d_csr.col, d_csr.val,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    finishSetup(s, d_csr.rows, d_csr.cols, d_x, d_y);
    return s;
}

CusparseSpmv cusparseSpmvCsc(const DeviceCsc& d_csc, float* d_x, float* d_y)
{
    CusparseSpmv s;
    CUSPARSE_CHECK(cusparseCreateCsc(&s.a, d_csc.rows, d_csc.cols, d_csc.nnz,
                                     d_csc.col_ptr, d_csc.row, d_csc.val,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    finishSetup(s, d_csc.rows, d_csc.cols, d_x, d_y);
    return s;
}

void cusparseSpmvRun(const CusparseSpmv& s)
{
    // beta = 0: y is overwritten, so (unlike our COO and CSC) no zeroing of y is needed
    CUSPARSE_CHECK(cusparseSpMV(cusparseHandle(), CUSPARSE_OPERATION_NON_TRANSPOSE,
                                &ALPHA, s.a, s.x, &BETA, s.y, CUDA_R_32F,
                                CUSPARSE_SPMV_ALG_DEFAULT, s.buffer));
}

void cusparseSpmvDestroy(CusparseSpmv& s)
{
    CUSPARSE_CHECK(cusparseDestroySpMat(s.a));
    CUSPARSE_CHECK(cusparseDestroyDnVec(s.x));
    CUSPARSE_CHECK(cusparseDestroyDnVec(s.y));
    s.a = nullptr;
    s.x = nullptr;
    s.y = nullptr;
}
