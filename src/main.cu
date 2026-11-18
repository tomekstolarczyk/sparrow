#include <cstdio>
#include <cstdlib>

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

int main ()
{
    printf("SIEMANO\n");

    firstKernel<<<1,1000>>>();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}




