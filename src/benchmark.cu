#include "benchmark.h"

#include <chrono>
#include <cstdio>

#include "gpu_resources.h"
#include "cpu_gpu_transfer.h"
#include "spmm_cpu.h"
#include "spmm_cusparse.h"
#include "spmm_gpu.h"
#include "spmv_cpu.h"
#include "spmv_cusparse.h"
#include "spmv_gpu.h"

// dopuszczalny blad wzgledny przy porownaniu GPU z CPU
static const float TOLERANCE = 1e-5f;

// ile razy powtarzamy pomiar, czas jednego przebiegu to srednia
static const int GPU_REPEATS = 100;
static const int CPU_REPEATS = 10;
static const int SPMM_GPU_REPEATS = 20;
static const int SPMM_CPU_REPEATS = 3;

// wyniki do tego rozmiaru wypisujemy w calosci zeby dalo sie je sprawdzic recznie
static const int SMALL_SIZE = 20;


// ---------------------------------------------------------------------------------------------
// wspolne dla SpMV i SpMM

double cpuTimeMs()
{
    std::chrono::duration<double, std::milli> sinceStart =
        std::chrono::steady_clock::now().time_since_epoch();
    return sinceStart.count();
}

// czas mierzony przez samo GPU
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

// czeka az GPU dojdzie do eventu stop i zwraca czas w ms
static float stopGpuTimer(GpuTimer& timer)
{
    CUDA_CHECK(cudaEventRecord(timer.stop));
    CUDA_CHECK(cudaEventSynchronize(timer.stop)); 

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, timer.start, timer.stop));
    CUDA_CHECK(cudaEventDestroy(timer.start));
    CUDA_CHECK(cudaEventDestroy(timer.stop));
    return ms;
}

// pamiec karty: teoretyczna przepustowosc w GB/s = zegar pamieci * szerokosc szyny w bajtach * 2
// i rozmiar cache L2 w bajtach
static void gpuMemoryInfo(double& peakGBs, double& l2Bytes)
{
    int device = 0;
    int memoryClockKHz = 0;
    int busWidthBits = 0;
    int l2 = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&memoryClockKHz, cudaDevAttrMemoryClockRate, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&busWidthBits, cudaDevAttrGlobalMemoryBusWidth, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device));
    peakGBs = 2.0 * memoryClockKHz * 1e3 * (busWidthBits / 8.0) / 1e9;
    l2Bytes = l2;
}

// true jesli format wybrany przez uzytkownika obejmuje ten format
static bool isChosen(Format format, Format chosen)
{
    if (chosen == FORMAT_ALL)
    {
        return true;
    }
    return format == chosen;
}

// czeka na kernel, kopiuje jego wynik na CPU i porownuje z wynikiem CPU
static bool checkGpuResult(const float* d_result, const std::vector<float>& cpu,
                           const std::vector<float>& absSum)
{
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> gpu;
    copyToHost(d_result, cpu.size(), gpu);
    return compareResults(gpu, cpu, absSum, TOLERANCE);
}

// jedna linia tabeli wynikow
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


// ---------------------------------------------------------------------------------------------
// SpMV: y = A x

// 7 wariantow: nasze 4 kernele i cuSPARSE w 3 formatach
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
static const int KERNEL_COUNT = 4;       
static const int SPMV_VARIANT_COUNT = 7; 
static const char* const KERNEL_NAMES[SPMV_VARIANT_COUNT] = {"COO", "CSR scalar", "CSR vector", "CSC",
                                                             "cuSPARSE COO", "cuSPARSE CSR", "cuSPARSE CSC"};
static const Format SPMV_FORMATS[SPMV_VARIANT_COUNT] = {FORMAT_COO, FORMAT_CSR, FORMAT_CSR, FORMAT_CSC,
                                                        FORMAT_COO, FORMAT_CSR, FORMAT_CSC};

// macierz w trzech formatach, x i y, wszystko w pamieci GPU
struct SpmvGpuData
{
    DeviceCoo coo;
    DeviceCsr csr;
    DeviceCsc csc;
    float* x = nullptr;
    float* y = nullptr;
    // cuSPARSE na tych samych tablicach
    CusparseSpmv cusparseCoo;
    CusparseSpmv cusparseCsr;
    CusparseSpmv cusparseCsc;
};

// odpala jeden wariant 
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

bool benchmarkSpmv(const CooMatrix& coo, const std::vector<float>& x, Format format, std::vector<float>& yGpu)
{
    int rows = coo.rows;
    int cols = coo.cols;
    int nnz = coo.nnz();

    // ========== 1. konwersje COO -> CSR i CSC na CPU ==========
    double start = cpuTimeMs();
    CsrMatrix csr = cooToCsr(coo);
    CscMatrix csc = cooToCsc(coo);
    double convertMs = cpuTimeMs() - start;

    // ========== 2. wynik i czas na CPU ==========
    // pierwszy przebieg daje wynik do sprawdzania, kolejne mierzymy
    // absSum potrzebne jest tylko do sprawdzania wiec liczymy je raz, poza pomiarem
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

    // ========== 3. kopiowanie na GPU (host -> device), raz dla wszystkich wariantow ==========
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

    // cuSPARSE
    d.cusparseCoo = cusparseSpmvCoo(d.coo, d.x, d.y);
    d.cusparseCsr = cusparseSpmvCsr(d.csr, d.x, d.y);
    d.cusparseCsc = cusparseSpmvCsc(d.csc, d.x, d.y);

    printf("  CPU: conversions %.1f ms, SpMV %.3f ms\n", convertMs, cpuMs);
    printf("  host -> device: COO %.1f ms, CSR %.1f ms, CSC %.1f ms\n",
           uploadCooMs, uploadCsrMs, uploadCscMs);

    // ========== 4. pierwszy przebieg kazdego wariantu: rozgrzewka i sprawdzenie z CPU ==========
    bool allOk = true;
    SpmvKernel resultKernel = SPMV_COO; // ostatni sprawdzony kernel, jego y wraca na CPU
    printf("  check against the CPU:\n");
    for (int k = 0; k < SPMV_VARIANT_COUNT; k++)
    {
        if (isChosen(SPMV_FORMATS[k], format))
        {
            printf("    %-12s", KERNEL_NAMES[k]);

            // y wypelniamy NaN (wszystkie bity 1), zeby kernel ktory pominie jakies y[i]
            // nie przeszedl testu dzieki staremu dobremu wynikowi
            CUDA_CHECK(cudaMemset(d.y, 0xFF, rows * sizeof(float)));

            runSpmv(static_cast<SpmvKernel>(k), d);
            allOk = checkGpuResult(d.y, yCpu, absSum) && allOk;

            if (k < KERNEL_COUNT)
            {
                resultKernel = static_cast<SpmvKernel>(k);
            }
        }
    }

    // device -> host: wraca tylko y. cuSPARSE pisze do tego samego y i byl sprawdzany ostatni,
    // a na CPU ma wrocic wynik naszego kernela, wiec liczymy y jeszcze raz
    runSpmv(resultKernel, d);
    startGpuTimer(timer);
    copyToHost(d.y, rows, yGpu);
    float downloadMs = stopGpuTimer(timer);
    printf("  device -> host: y %.3f ms\n", downloadMs);

    // maly wynik wypisujemy w calosci, np. dla data/example_A.csv zeby sprawdzic go recznie
    if (rows <= SMALL_SIZE)
    {
        printf("  y =");
        for (int i = 0; i < rows; i++)
        {
            printf(" %g", yGpu[i]);
        }
        printf("\n");
    }

    // ========== 5. pomiar: GPU_REPEATS przebiegow kazdego wariantu i tabela ==========

    // najmniej bajtow ktore wariant musi przeniesc, kazda tablica raz: macierz w jego formacie,
    // odczyt x i zapis y. naprawde jest wiecej (np. x czytane wiele razy) wiec to dolna granica
    double vectors = 4.0 * cols + 4.0 * rows;
    double bytes[3];
    bytes[FORMAT_COO] = 12.0 * nnz + vectors;                   // row, col, val
    bytes[FORMAT_CSR] = 8.0 * nnz + 4.0 * (rows + 1) + vectors; // col, val, row_ptr
    bytes[FORMAT_CSC] = 8.0 * nnz + 4.0 * (cols + 1) + vectors; // row, val, col_ptr

    double peakGBs = 0.0;
    double l2Bytes = 0.0;
    gpuMemoryInfo(peakGBs, l2Bytes);
    printf("  %-14s %10s %9s %9s %8s %9s\n", "", "time [ms]", "GFLOP/s", "GB/s", "% peak", "vs CPU");
    printResultLine("CPU", cpuMs, 2.0 * nnz, bytes[FORMAT_CSR], false, peakGBs, cpuMs);

    for (int k = 0; k < SPMV_VARIANT_COUNT; k++)
    {
        if (isChosen(SPMV_FORMATS[k], format))
        {
            startGpuTimer(timer);
            for (int r = 0; r < GPU_REPEATS; r++)
            {
                runSpmv(static_cast<SpmvKernel>(k), d);
            }
            double ms = stopGpuTimer(timer) / GPU_REPEATS;

            printResultLine(KERNEL_NAMES[k], ms, 2.0 * nnz, bytes[SPMV_FORMATS[k]], true, peakGBs, cpuMs);
        }
    }

    // macierz ktora miesci sie w L2 po pierwszym przebiegu jest czytana z L2 a nie z pamieci,
    // wiec przepustowosc moze wyjsc wieksza niz teoretyczna przepustowosc pamieci
    if (bytes[FORMAT_CSR] < l2Bytes)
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
// SpMM: C = A B, te same cztery warianty i te same etapy co SpMV wyzej

enum SpmmKernel
{
    SPMM_COO,
    SPMM_CSR_SCALAR,
    SPMM_CSR_VECTOR,
    SPMM_CSC
};
static const Format SPMM_FORMATS[KERNEL_COUNT] = {FORMAT_COO, FORMAT_CSR, FORMAT_CSR, FORMAT_CSC};

// A i B w trzech formatach i C, wszystko w pamieci GPU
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

// odpala jeden kernel 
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

// sprawdza wynik cuSPARSE SpGEMM z CPU: kopiuje go na CPU,
// rozkleja w gesta macierz i porownuje tak jak nasze geste C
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

bool benchmarkSpmm(const CooMatrix& a, const CooMatrix& b, Format format, std::vector<float>& cGpu)
{
    if (a.cols != b.rows)
    {
        printf("  WRONG SIZES: A has %d columns, B has %d rows\n", a.cols, b.rows);
        return false;
    }
    size_t cSize = static_cast<size_t>(a.rows) * b.cols;

    // ========== 1. konwersje COO -> CSR i CSC na CPU (obie macierze) ==========
    double start = cpuTimeMs();
    CsrMatrix aCsr = cooToCsr(a);
    CsrMatrix bCsr = cooToCsr(b);
    CscMatrix aCsc = cooToCsc(a);
    CscMatrix bCsc = cooToCsc(b);
    double convertMs = cpuTimeMs() - start;

    // praca problemu: 2 dzialania na kazdy iloczyn a_ik * b_kj
    long long products = spmmProducts(aCsr, bCsr);
    double flops = 2.0 * products;

    // ========== 2. wynik i czas na CPU ==========
    // pierwszy przebieg daje wynik do sprawdzania, kolejne mierzymy
    // absSum potrzebne jest tylko do sprawdzania wiec liczymy je raz, poza pomiarem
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

    // ========== 3. kopiowanie na GPU (host -> device), A i B razem w kazdym formacie ==========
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

    // ========== 4. pierwszy przebieg kazdego wariantu: rozgrzewka i sprawdzenie z CPU ==========
    // bez wypelniania NaN jak w SpMV, bo kazda funkcja SpMM sama zeruje C przed kernelem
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

    // cuSPARSE SpGEMM na tych samych tablicach CSR 
    bool runCusparse = isChosen(FORMAT_CSR, format);
    CusparseSpgemm spgemm;
    if (runCusparse)
    {
        spgemm = cusparseSpgemmSetup(d.aCsr, d.bCsr);
        cusparseSpgemmRun(spgemm);
        printf("    %-12s", "cuSPARSE*");
        allOk = checkCusparseSpgemm(spgemm, cCpu, absSum) && allOk;
    }

    // device -> host: wraca cale geste C, policzone przez ostatni sprawdzony nasz kernel
    // (cuSPARSE ma wlasne tablice na rzadkie C, wiec go nie nadpisal)
    startGpuTimer(timer);
    copyToHost(d.c, cSize, cGpu);
    float downloadMs = stopGpuTimer(timer);
    printf("  device -> host: C %.3f ms\n", downloadMs);

    // male C wypisujemy w calosci, np. data/example_A.csv razy data/example_B.csv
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

    // ========== 5. pomiar: SPMM_GPU_REPEATS przebiegow kazdego wariantu i tabela ==========

    // najmniej bajtow: A i B w formacie wariantu czytane raz i geste C zapisane raz
    double writeC = 4.0 * cSize;
    double bytes[3];
    bytes[FORMAT_COO] = 12.0 * (a.nnz() + b.nnz()) + writeC;
    bytes[FORMAT_CSR] = 8.0 * (a.nnz() + b.nnz()) + 4.0 * (a.rows + 1) + 4.0 * (b.rows + 1) + writeC;
    bytes[FORMAT_CSC] = 8.0 * (a.nnz() + b.nnz()) + 4.0 * (a.cols + 1) + 4.0 * (b.cols + 1) + writeC;

    double peakGBs = 0.0;
    double l2Bytes = 0.0;
    gpuMemoryInfo(peakGBs, l2Bytes);
    printf("  %-14s %10s %9s %9s %8s %9s\n", "", "time [ms]", "GFLOP/s", "GB/s", "% peak", "vs CPU");
    printResultLine("CPU", cpuMs, flops, bytes[FORMAT_CSR], false, peakGBs, cpuMs);

    for (int k = 0; k < KERNEL_COUNT; k++)
    {
        if (isChosen(SPMM_FORMATS[k], format))
        {
            startGpuTimer(timer);
            for (int r = 0; r < SPMM_GPU_REPEATS; r++)
            {
                runSpmm(static_cast<SpmmKernel>(k), d);
            }
            double ms = stopGpuTimer(timer) / SPMM_GPU_REPEATS;

            printResultLine(KERNEL_NAMES[k], ms, flops, bytes[SPMM_FORMATS[k]], true, peakGBs, cpuMs);
        }
    }

    // cuSPARSE: tutaj najmniej bajtow to A i B w CSR plus C zapisane jako CSR 
    if (runCusparse)
    {
        startGpuTimer(timer);
        for (int r = 0; r < SPMM_GPU_REPEATS; r++)
        {
            cusparseSpgemmRun(spgemm);
        }
        double spgemmMs = stopGpuTimer(timer) / SPMM_GPU_REPEATS;
        double spgemmBytes = bytes[FORMAT_CSR] - writeC + 8.0 * spgemm.nnzC + 4.0 * (a.rows + 1);
        printResultLine("cuSPARSE*", spgemmMs, flops, spgemmBytes, true, peakGBs, cpuMs);
        printf("  * cuSPARSE SpGEMM gives C in CSR: nnz(C) = %lld (%.1f%% of C), our kernels give a dense C\n",
               spgemm.nnzC, 100.0 * spgemm.nnzC / cSize);
        cusparseSpgemmDestroy(spgemm);
    }

    if (bytes[FORMAT_CSR] < l2Bytes)
    {
        printf("  note: the data fits in the L2 cache, %% peak is too high\n");
    }

    freeAllDevice();
    return allOk;
}
