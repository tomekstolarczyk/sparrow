#include <cstdio>
#include <cstdlib>

#include "generator.h"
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

// print a small COO matrix as a grid 
static void printDense(const CooMatrix& coo)
{
    std::vector<float> dense(static_cast<size_t>(coo.rows) * coo.cols, 0.0f);
    for (int e = 0; e < coo.nnz(); e++)
    {
        dense[static_cast<size_t>(coo.row[e]) * coo.cols + coo.col[e]] = coo.val[e];
    }

    // printing
    for (int i = 0; i < coo.rows; i++)
    {
        for (int c = 0; c < coo.cols; c++)
        {
            float v = dense[static_cast<size_t>(i) * coo.cols + c];
            if (v == 0.0f)
                printf("  .  ");
            else
                printf(" %.2f", v);
        }
        printf("\n");
    }
    printf("nnz = %d\n\n", coo.nnz());
}

int main()
{
    printf("random 8x10, density 0.3:\n");
    printDense(generateRandom(8, 10, 0.3f, 42));

    printf("banded 8x8, half-width 1:\n");
    printDense(generateBanded(8, 8, 1, 42));

    // bigger one: only check that nnz is close to rows * cols * density
    CooMatrix big = generateRandom(10000, 10000, 0.01f, 42);
    printf("random 10000x10000, density 0.01: nnz = %d (expected about %d)\n",
           big.nnz(), 10000 * 10000 / 100);

    return 0;
}
