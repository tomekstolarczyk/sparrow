#include <cstdio>
#include <cstdlib>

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

__global__ void firstKernel()
{
    int index = threadIdx.x;
    printf("%d\n", index);
}

int main()
{
    firstKernel<<<1, 1000>>>();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}