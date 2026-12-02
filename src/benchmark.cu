#include "benchmark.h"

#include <chrono>
#include <cstdio>

#include "cuda_check.h"
#include "gpu_transfer.h"
#include "spmm_cpu.h"
#include "spmm_cusparse.h"
#include "spmm_gpu.h"
#include "spmv_cpu.h"
#include "spmv_cusparse.h"
#include "spmv_gpu.h"

// relative tolerance of the GPU vs CPU comparison
static const float TOLERANCE = 1e-5f;

static const int GPU_REPEATS = 100;
static const int CPU_REPEATS = 10;
static const int SPMM_GPU_REPEATS = 20;
static const int SPMM_CPU_REPEATS = 3;

// The four SpMV kernels and cuSPARSE in the three formats, numbered so that they can be run in a loop
enum SpmvKernel
{
    SPMV_COO,
    SPMV_CSR_SCALAR,
    SPMV_CSR_VECTOR,
    SPMV_CSC,
    SPMV_CUSPARSE_COO,
    SPMV_CUSPARSE_CSR,
    SPMV_CUSPARSE_CSC
};
static const int KERNEL_COUNT = 4; // our kernels, also used by SpMM
static const int SPMV_VARIANT_COUNT = 7; // our kernels + cuSPARSE
static const char* const KERNEL_NAMES[SPMV_VARIANT_COUNT] = {"COO", "CSR scalar", "CSR vector", "CSC",
                                                             "cuSPARSE COO", "cuSPARSE CSR", "cuSPARSE CSC"};

// The format every variant works on, so that the format argument can choose the variants
static const Format SPMV_FORMATS[SPMV_VARIANT_COUNT] = {FORMAT_COO, FORMAT_CSR, FORMAT_CSR, FORMAT_CSC,
                                                        FORMAT_COO, FORMAT_CSR, FORMAT_CSC};

// true if the format argument chosen by the user includes this format
static bool isChosen(Format format, Format chosen)
{
    if (chosen == FORMAT_ALL)
    {
        return true;
    }
    return format == chosen;
}

// results up to this size are printed whole, so that they can be checked by hand
static const int SMALL_SIZE = 20;

// The matrix in all three formats, x and y, all in GPU memory
struct SpmvGpuData
{
    DeviceCoo coo;
    DeviceCsr csr;
    DeviceCsc csc;
    float* x = nullptr;
    float* y = nullptr;

    // cuSPARSE on the same arrays
    CusparseSpmv cusparseCoo;
    CusparseSpmv cusparseCsr;
    CusparseSpmv cusparseCsc;
};

// Starts one kernel (does not wait for it)
static void runSpmv(SpmvKernel kernel, const SpmvGpuData& d)
{
    switch (kernel)
    {
        case SPMV_COO:
            spmvCoo(d.coo, d.x, d.y);
            break;
        case SPMV_CSR_SCALAR:
            spmvCsrScalar(d.csr, d.x, d.y);
            break;
        case SPMV_CSR_VECTOR:
            spmvCsrVector(d.csr, d.x, d.y);
            break;
        case SPMV_CSC:
            spmvCsc(d.csc, d.x, d.y);
            break;
        case SPMV_CUSPARSE_COO:
            cusparseSpmvRun(d.cusparseCoo);
            break;
        case SPMV_CUSPARSE_CSR:
            cusparseSpmvRun(d.cusparseCsr);
            break;
        case SPMV_CUSPARSE_CSC:
            cusparseSpmvRun(d.cusparseCsc);
            break;
    }
}

double cpuTimeMs()
{
    std::chrono::duration<double, std::milli> sinceStart =
        std::chrono::steady_clock::now().time_since_epoch();
    return sinceStart.count();
}

// Time measured by the GPU itself
struct GpuTimer
{
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
};

static void startGpuTimer(GpuTimer& timer)
{
    CUDA_CHECK(cudaEventCreate(&timer.start));
    CUDA_CHECK(cudaEventCreate(&timer.stop));
    CUDA_CHECK(cudaEventRecord(timer.start));
}

// Waits until the GPU reaches the stop event, then returns the time in ms
static float stopGpuTimer(GpuTimer& timer)
{
    CUDA_CHECK(cudaEventRecord(timer.stop));
    CUDA_CHECK(cudaEventSynchronize(timer.stop)); // also reports errors from the measured kernels

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, timer.start, timer.stop));
    CUDA_CHECK(cudaEventDestroy(timer.start));
    CUDA_CHECK(cudaEventDestroy(timer.stop));
    return ms;
}

// Theoretical memory bandwidth of the GPU in GB/s = memory clock * bus width in bytes,
// times 2 because the memory sends data twice per clock tick 
static double peakBandwidthGBs()
{
    int device = 0;
    int memoryClockKHz = 0;
    int busWidthBits = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&memoryClockKHz, cudaDevAttrMemoryClockRate, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&busWidthBits, cudaDevAttrGlobalMemoryBusWidth, device));
    return 2.0 * memoryClockKHz * 1e3 * (busWidthBits / 8.0) / 1e9;
}

// Size of the L2 cache in bytes
static double l2CacheBytes()
{
    int device = 0;
    int l2Bytes = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&l2Bytes, cudaDevAttrL2CacheSize, device));
    return l2Bytes;
}

// Size of one sparse matrix in each format, in bytes (4-byte int indices, 4-byte float values)
static double cooBytes(int nnz)
{
    return 12.0 * nnz; // row, col, val
}

static double csrBytes(int rows, int nnz)
{
    return 8.0 * nnz + 4.0 * (rows + 1); // col, val, row_ptr
}

static double cscBytes(int cols, int nnz)
{
    return 8.0 * nnz + 4.0 * (cols + 1); // row, val, col_ptr
}

// The least number of bytes a kernel has to move: every array read or written once.
// The real traffic is bigger (e.g. x is read many times), so the bandwidth computed
// from it is a lower bound.
static double minimalBytes(SpmvKernel kernel, int rows, int cols, int nnz)
{
    double vectors = 4.0 * cols + 4.0 * rows; // read x, write y

    if (kernel == SPMV_COO || kernel == SPMV_CUSPARSE_COO)
    {
        return cooBytes(nnz) + vectors;
    }
    if (kernel == SPMV_CSC || kernel == SPMV_CUSPARSE_CSC)
    {
        return cscBytes(cols, nnz) + vectors;
    }
    return csrBytes(rows, nnz) + vectors;
}

// Fills y with NaN before a kernel (all bits set = NaN), so if a kernel leaves
// some y[i] unwritten, the check finds it instead of seeing an old correct result
static void fillWithNan(float* d_y, size_t count)
{
    CUDA_CHECK(cudaMemset(d_y, 0xFF, count * sizeof(float)));
}

// Waits for the kernel, copies y to the host and compares it with the CPU result
static bool checkGpuResult(const float* d_y, const std::vector<float>& yCpu,
                           const std::vector<float>& absSum)
{
    CUDA_CHECK(cudaDeviceSynchronize()); // waits for the kernel, reports errors from its run

    std::vector<float> yGpu;
    copyToHost(d_y, yCpu.size(), yGpu);
    return compareResults(yGpu, yCpu, absSum, TOLERANCE);
}

// One line of the results table. flops = floating point operations of the problem
// (SpMV: multiply and add per nonzero, SpMM: per product a_ik * b_kj).
static void printResultLine(const char* name, double ms, double flops, double bytes,
                            bool isGpu, double peakGBs, double cpuMs)
{
    double gflops = flops / (ms * 1e-3) / 1e9;
    double gbs = bytes / (ms * 1e-3) / 1e9;

    printf("    %-12s %10.3f %9.1f %9.1f", name, ms, gflops, gbs);
    if (isGpu)
    {
        printf(" %7.1f%%", 100.0 * gbs / peakGBs);
    }
    else
    {
        printf(" %8s", "-");
    }
    printf(" %8.1fx\n", cpuMs / ms);
}

bool benchmarkSpmv(const CooMatrix& coo, const std::vector<float>& x, Format format)
{
    int rows = coo.rows;
    int cols = coo.cols;
    int nnz = coo.nnz();

    // 1. conversions on the CPU
    double start = cpuTimeMs();
    CsrMatrix csr = cooToCsr(coo);
    CscMatrix csc = cooToCsc(coo);
    double convertMs = cpuTimeMs() - start;

    // 2. CPU reference: the first run gives the result for the checks, the next ones are measured.
    //    absSum is only needed for the checks, so it is computed once and not timed.
    std::vector<float> yCpu;
    std::vector<float> absSum;
    spmvCpu(csr, x, yCpu);
    rowAbsSums(csr, x, absSum);

    start = cpuTimeMs();
    for (int r = 0; r < CPU_REPEATS; r++)
    {
        spmvCpu(csr, x, yCpu);
    }
    double cpuMs = (cpuTimeMs() - start) / CPU_REPEATS;

    // 3. host -> device, once for all kernels (allocation + copy)
    SpmvGpuData d;
    GpuTimer timer;

    startGpuTimer(timer);
    d.coo = uploadCoo(coo);
    float uploadCooMs = stopGpuTimer(timer);

    startGpuTimer(timer);
    d.csr = uploadCsr(csr);
    float uploadCsrMs = stopGpuTimer(timer);

    startGpuTimer(timer);
    d.csc = uploadCsc(csc);
    float uploadCscMs = stopGpuTimer(timer);

    d.x = copyToDevice(x);
    d.y = static_cast<float*>(deviceAlloc(rows * sizeof(float)));

    // cuSPARSE: describe our arrays and allocate its work buffers (once, not measured)
    d.cusparseCoo = cusparseSpmvCoo(d.coo, d.x, d.y);
    d.cusparseCsr = cusparseSpmvCsr(d.csr, d.x, d.y);
    d.cusparseCsc = cusparseSpmvCsc(d.csc, d.x, d.y);

    printf("  CPU: conversions %.1f ms, SpMV %.3f ms\n", convertMs, cpuMs);
    printf("  host -> device: COO %.1f ms, CSR %.1f ms, CSC %.1f ms\n",
           uploadCooMs, uploadCsrMs, uploadCscMs);

    // 4. the first run of every kernel: warm-up and the check against the CPU
    bool allOk = true;
    printf("  check against the CPU:\n");
    for (int k = 0; k < SPMV_VARIANT_COUNT; k++)
    {
        if (isChosen(SPMV_FORMATS[k], format))
        {
            printf("    %-12s", KERNEL_NAMES[k]);
            fillWithNan(d.y, rows);
            runSpmv(static_cast<SpmvKernel>(k), d);
            allOk = checkGpuResult(d.y, yCpu, absSum) && allOk;
        }
    }

    // device -> host: only y comes back
    std::vector<float> yGpu;
    startGpuTimer(timer);
    copyToHost(d.y, rows, yGpu);
    float downloadMs = stopGpuTimer(timer);
    printf("  device -> host: y %.3f ms\n", downloadMs);

    // a small y is printed whole, e.g. the one of data/example_A.mtx, to check it by hand
    if (rows <= SMALL_SIZE)
    {
        printf("  y =");
        for (int i = 0; i < rows; i++)
        {
            printf(" %g", yGpu[i]);
        }
        printf("\n");
    }

    // 5. measurement: GPU_REPEATS runs one after another, no waiting in between
    double peakGBs = peakBandwidthGBs();
    printf("  %-14s %10s %9s %9s %8s %9s\n", "", "time [ms]", "GFLOP/s", "GB/s", "% peak", "vs CPU");
    printResultLine("CPU", cpuMs, 2.0 * nnz, minimalBytes(SPMV_CSR_SCALAR, rows, cols, nnz), false, peakGBs, cpuMs);

    for (int k = 0; k < SPMV_VARIANT_COUNT; k++)
    {
        if (isChosen(SPMV_FORMATS[k], format))
        {
            SpmvKernel kernel = static_cast<SpmvKernel>(k);

            startGpuTimer(timer);
            for (int r = 0; r < GPU_REPEATS; r++)
            {
                runSpmv(kernel, d);
            }
            double ms = stopGpuTimer(timer) / GPU_REPEATS;

            printResultLine(KERNEL_NAMES[k], ms, 2.0 * nnz, minimalBytes(kernel, rows, cols, nnz), true, peakGBs, cpuMs);
        }
    }

    // a matrix that fits in the L2 cache is read from L2 after the first run, not from
    // the main memory, so its bandwidth can come out above the main memory peak
    if (minimalBytes(SPMV_CSR_SCALAR, rows, cols, nnz) < l2CacheBytes())
    {
        printf("  note: the matrix fits in the L2 cache, %% peak is too high\n");
    }

    cusparseSpmvDestroy(d.cusparseCoo);
    cusparseSpmvDestroy(d.cusparseCsr);
    cusparseSpmvDestroy(d.cusparseCsc);
    freeAllDevice();
    return allOk;
}


// ---------------------------------------------------------------------------------------------
// SpMM: C = A B, with the same four variants and the same steps as SpMV above

enum SpmmKernel
{
    SPMM_COO,
    SPMM_CSR_SCALAR,
    SPMM_CSR_VECTOR,
    SPMM_CSC
};
// the names in KERNEL_NAMES are the same as for SpMV
static const Format SPMM_FORMATS[KERNEL_COUNT] = {FORMAT_COO, FORMAT_CSR, FORMAT_CSR, FORMAT_CSC};

// A and B in all three formats and C, all in GPU memory
struct SpmmGpuData
{
    DeviceCoo aCoo;
    DeviceCoo bCoo;
    DeviceCsr aCsr;
    DeviceCsr bCsr;
    DeviceCsc aCsc;
    DeviceCsc bCsc;
    float* c = nullptr;
};

// Starts one kernel (does not wait for it)
static void runSpmm(SpmmKernel kernel, const SpmmGpuData& d)
{
    switch (kernel)
    {
        case SPMM_COO:
            spmmCoo(d.aCoo, d.bCoo, d.c);
            break;
        case SPMM_CSR_SCALAR:
            spmmCsrScalar(d.aCsr, d.bCsr, d.c);
            break;
        case SPMM_CSR_VECTOR:
            spmmCsrVector(d.aCsr, d.bCsr, d.c);
            break;
        case SPMM_CSC:
            spmmCsc(d.aCsc, d.bCsc, d.c);
            break;
    }
}

// Least bytes for SpMM: read A and B once, write C once (n * p floats). With a dense C
// the write of C is usually most of it. The kernels also zero C first and read C in +=,
// so the real traffic is bigger.
static double spmmMinimalBytes(SpmmKernel kernel, const CooMatrix& a, const CooMatrix& b)
{
    double writeC = 4.0 * a.rows * b.cols;

    if (kernel == SPMM_COO)
    {
        return cooBytes(a.nnz()) + cooBytes(b.nnz()) + writeC;
    }
    if (kernel == SPMM_CSC)
    {
        return cscBytes(a.cols, a.nnz()) + cscBytes(b.cols, b.nnz()) + writeC;
    }
    return csrBytes(a.rows, a.nnz()) + csrBytes(b.rows, b.nnz()) + writeC;
}

// Checks the cuSPARSE SpGEMM result (C in CSR) against the CPU: copies it to the host,
// spreads it into a dense matrix and compares it like our dense C
static bool checkCusparseSpgemm(const CusparseSpgemm& s, const std::vector<float>& cCpu,
                                const std::vector<float>& absSum)
{
    std::vector<int> rowPtr;
    std::vector<int> col;
    std::vector<float> val;
    copyToHost(s.cRowPtr, s.rows + 1, rowPtr);
    copyToHost(s.cCol, s.nnzC, col);
    copyToHost(s.cVal, s.nnzC, val);

    std::vector<float> cDense(static_cast<size_t>(s.rows) * s.cols, 0.0f);
    for (int i = 0; i < s.rows; i++)
    {
        for (int e = rowPtr[i]; e < rowPtr[i + 1]; e++)
        {
            cDense[static_cast<size_t>(i) * s.cols + col[e]] = val[e];
        }
    }
    return compareResults(cDense, cCpu, absSum, TOLERANCE);
}

bool benchmarkSpmm(const CooMatrix& a, const CooMatrix& b, Format format)
{
    if (a.cols != b.rows)
    {
        printf("  WRONG SIZES: A has %d columns, B has %d rows\n", a.cols, b.rows);
        return false;
    }
    size_t cSize = static_cast<size_t>(a.rows) * b.cols;

    // 1. conversions on the CPU (both matrices)
    double start = cpuTimeMs();
    CsrMatrix aCsr = cooToCsr(a);
    CsrMatrix bCsr = cooToCsr(b);
    CscMatrix aCsc = cooToCsc(a);
    CscMatrix bCsc = cooToCsc(b);
    double convertMs = cpuTimeMs() - start;

    // work of the problem: 2 operations per product a_ik * b_kj
    long long products = spmmProducts(aCsr, bCsr);
    double flops = 2.0 * products;

    // 2. CPU reference: the first run gives the result for the checks, the next ones are measured.
    //    absSum is only needed for the checks, so it is computed once and not timed.
    std::vector<float> cCpu;
    std::vector<float> absSum;
    spmmCpu(aCsr, bCsr, cCpu);
    spmmAbsSums(aCsr, bCsr, absSum);

    start = cpuTimeMs();
    for (int r = 0; r < SPMM_CPU_REPEATS; r++)
    {
        spmmCpu(aCsr, bCsr, cCpu);
    }
    double cpuMs = (cpuTimeMs() - start) / SPMM_CPU_REPEATS;

    // 3. host -> device, once for all kernels (allocation + copy), A and B together per format
    SpmmGpuData d;
    GpuTimer timer;

    startGpuTimer(timer);
    d.aCoo = uploadCoo(a);
    d.bCoo = uploadCoo(b);
    float uploadCooMs = stopGpuTimer(timer);

    startGpuTimer(timer);
    d.aCsr = uploadCsr(aCsr);
    d.bCsr = uploadCsr(bCsr);
    float uploadCsrMs = stopGpuTimer(timer);

    startGpuTimer(timer);
    d.aCsc = uploadCsc(aCsc);
    d.bCsc = uploadCsc(bCsc);
    float uploadCscMs = stopGpuTimer(timer);

    d.c = static_cast<float*>(deviceAlloc(cSize * sizeof(float)));

    printf("  products a_ik * b_kj: %lld, C: %d x %d = %.1f MB\n",
           products, a.rows, b.cols, cSize * 4.0 / 1e6);
    printf("  CPU: conversions %.1f ms, SpMM %.3f ms\n", convertMs, cpuMs);
    printf("  host -> device (A and B): COO %.1f ms, CSR %.1f ms, CSC %.1f ms\n",
           uploadCooMs, uploadCsrMs, uploadCscMs);

    // 4. the first run of every kernel: warm-up and the check against the CPU.
    //    No NaN fill as in SpMV: every SpMM function zeroes C itself before its kernel.
    bool allOk = true;
    printf("  check against the CPU:\n");
    for (int k = 0; k < KERNEL_COUNT; k++)
    {
        if (isChosen(SPMM_FORMATS[k], format))
        {
            printf("    %-12s", KERNEL_NAMES[k]);
            runSpmm(static_cast<SpmmKernel>(k), d);
            allOk = checkGpuResult(d.c, cCpu, absSum) && allOk;
        }
    }

    // cuSPARSE SpGEMM on the same CSR arrays (only with csr or all):
    // the first run allocates its buffers and C
    bool runCusparse = isChosen(FORMAT_CSR, format);
    CusparseSpgemm spgemm;
    if (runCusparse)
    {
        spgemm = cusparseSpgemmSetup(d.aCsr, d.bCsr);
        cusparseSpgemmRun(spgemm);
        printf("    %-12s", "cuSPARSE*");
        allOk = checkCusparseSpgemm(spgemm, cCpu, absSum) && allOk;
    }

    // device -> host: the whole C comes back
    std::vector<float> cGpu;
    startGpuTimer(timer);
    copyToHost(d.c, cSize, cGpu);
    float downloadMs = stopGpuTimer(timer);
    printf("  device -> host: C %.3f ms\n", downloadMs);

    // a small C is printed whole, e.g. data/example_A.mtx times data/example_B.mtx
    if (a.rows <= SMALL_SIZE && b.cols <= SMALL_SIZE)
    {
        for (int i = 0; i < a.rows; i++)
        {
            printf("   ");
            for (int j = 0; j < b.cols; j++)
            {
                printf(" %6g", cGpu[static_cast<size_t>(i) * b.cols + j]);
            }
            printf("\n");
        }
    }

    // 5. measurement: SPMM_GPU_REPEATS runs one after another, no waiting in between
    double peakGBs = peakBandwidthGBs();
    printf("  %-14s %10s %9s %9s %8s %9s\n", "", "time [ms]", "GFLOP/s", "GB/s", "% peak", "vs CPU");
    printResultLine("CPU", cpuMs, flops, spmmMinimalBytes(SPMM_CSR_SCALAR, a, b), false, peakGBs, cpuMs);

    for (int k = 0; k < KERNEL_COUNT; k++)
    {
        if (isChosen(SPMM_FORMATS[k], format))
        {
            SpmmKernel kernel = static_cast<SpmmKernel>(k);

            startGpuTimer(timer);
            for (int r = 0; r < SPMM_GPU_REPEATS; r++)
            {
                runSpmm(kernel, d);
            }
            double ms = stopGpuTimer(timer) / SPMM_GPU_REPEATS;

            printResultLine(KERNEL_NAMES[k], ms, flops, spmmMinimalBytes(kernel, a, b), true, peakGBs, cpuMs);
        }
    }

    // cuSPARSE: its least traffic is A and B in CSR plus C written as CSR (not dense)
    if (runCusparse)
    {
        startGpuTimer(timer);
        for (int r = 0; r < SPMM_GPU_REPEATS; r++)
        {
            cusparseSpgemmRun(spgemm);
        }
        double spgemmMs = stopGpuTimer(timer) / SPMM_GPU_REPEATS;
        double spgemmBytes = csrBytes(a.rows, a.nnz()) + csrBytes(b.rows, b.nnz())
                             + csrBytes(a.rows, static_cast<int>(spgemm.nnzC));
        printResultLine("cuSPARSE*", spgemmMs, flops, spgemmBytes, true, peakGBs, cpuMs);
        printf("  * cuSPARSE SpGEMM gives C in CSR: nnz(C) = %lld (%.1f%% of C), our kernels give a dense C\n",
               spgemm.nnzC, 100.0 * spgemm.nnzC / cSize);
        cusparseSpgemmDestroy(spgemm);
    }

    if (spmmMinimalBytes(SPMM_CSR_SCALAR, a, b) < l2CacheBytes())
    {
        printf("  note: the data fits in the L2 cache, %% peak is too high\n");
    }

    freeAllDevice();
    return allOk;
}
