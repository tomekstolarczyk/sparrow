#include <cstdio>
#include <cstdlib>

#include "matrix.h"

// the project assumes 4-byte int indices and 4-byte float values (see docs)
static_assert(sizeof(int) == 4 && sizeof(float) == 4, "expected 4-byte int and float");

// check CUDA call outcome, if error then print what and where and end program
#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err_ = (call);                                         \
        if (err_ != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                \
                    cudaGetErrorName(err_), __FILE__, __LINE__,            \
                    cudaGetErrorString(err_));                             \
            exit(EXIT_FAILURE);                                            \
        }                                                                  \
    } while (0)

static void printArray(const char* name, const std::vector<int>& a)
{
    printf("%-8s= [", name);
    for (size_t i = 0; i < a.size(); i++)
        printf(i + 1 < a.size() ? "%d, " : "%d", a[i]);
    printf("]\n");
}

int main()
{
    // temporary test
    CooMatrix coo;
    coo.rows = 3;
    coo.cols = 3;
    coo.row = {0, 1, 2, 2};
    coo.col = {0, 2, 0, 2};
    coo.val = {5, 3, 2, 4};

    CsrMatrix csr = cooToCsr(coo);
    printArray("row_ptr", csr.row_ptr);
    printArray("col", csr.col);

    CscMatrix csc = cooToCsc(coo);
    printArray("col_ptr", csc.col_ptr);
    printArray("row", csc.row);
    return 0;
}
