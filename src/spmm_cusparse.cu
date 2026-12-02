#include "spmm_cusparse.h"

#include <cstddef>
#include <cstdint>

#include "gpu_resources.h"

// C = alpha * A B + beta * C, chcemy C = A B
static const float ALPHA = 1.0f;
static const float BETA = 0.0f;
static const cusparseOperation_t OP = CUSPARSE_OPERATION_NON_TRANSPOSE;

// opisuje jedna z naszych macierzy CSR dla cuSPARSE (tylko wskazniki, bez kopiowania)
static cusparseSpMatDescr_t describeCsr(const DeviceCsr& d_csr)
{
    cusparseSpMatDescr_t descr = nullptr;
    CUSPARSE_CHECK(cusparseCreateCsr(&descr, d_csr.rows, d_csr.cols, d_csr.nnz,
                                     d_csr.row_ptr, d_csr.col, d_csr.val,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    return descr;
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

    // 1. opis C: rozmiar znany, niezer jeszcze nie (podajemy tylko row_ptr)
    cusparseSpMatDescr_t c = nullptr;
    CUSPARSE_CHECK(cusparseCreateCsr(&c, s.rows, s.cols, 0, s.cRowPtr, nullptr, nullptr,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    cusparseSpGEMMDescr_t spgemm = nullptr;
    CUSPARSE_CHECK(cusparseSpGEMM_createDescr(&spgemm));

    // 2. szacowanie pracy: pierwsze wywolanie tylko mowi ile bufora potrzeba, drugie pracuje
    size_t bytes1 = 0;
    CUSPARSE_CHECK(cusparseSpGEMM_workEstimation(handle, OP, OP, &ALPHA, s.a, s.b, &BETA, c,
                                                 CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, spgemm,
                                                 &bytes1, nullptr));
    if (s.buffer1 == nullptr)
    {
        s.buffer1 = deviceAlloc(bytes1);
    }
    CUSPARSE_CHECK(cusparseSpGEMM_workEstimation(handle, OP, OP, &ALPHA, s.a, s.b, &BETA, c,
                                                 CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, spgemm,
                                                 &bytes1, s.buffer1));

    // 3. liczenie C: te same dwa wywolania
    size_t bytes2 = 0;
    CUSPARSE_CHECK(cusparseSpGEMM_compute(handle, OP, OP, &ALPHA, s.a, s.b, &BETA, c,
                                          CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, spgemm,
                                          &bytes2, nullptr));
    if (s.buffer2 == nullptr)
    {
        s.buffer2 = deviceAlloc(bytes2);
    }
    CUSPARSE_CHECK(cusparseSpGEMM_compute(handle, OP, OP, &ALPHA, s.a, s.b, &BETA, c,
                                          CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, spgemm,
                                          &bytes2, s.buffer2));

    // 4. teraz cuSPARSE zna liczbe niezer C: alokujemy col i val i copy przepisuje do nich wynik
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t nnz = 0;
    CUSPARSE_CHECK(cusparseSpMatGetSize(c, &rows, &cols, &nnz));
    s.nnzC = nnz;
    if (s.cCol == nullptr)
    {
        s.cCol = static_cast<int*>(deviceAlloc(s.nnzC * sizeof(int)));
        s.cVal = static_cast<float*>(deviceAlloc(s.nnzC * sizeof(float)));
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
}
