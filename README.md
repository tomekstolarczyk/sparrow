# sparrow 🐦

Sparse matrix–vector multiplication (SpMV, y = A·x) and sparse matrix–sparse matrix multiplication (SpMM, C = A·B)
on the GPU in CUDA, in the COO, CSR and CSC formats. Every result is checked against a CPU version, timed
and compared with NVIDIA's cuSPARSE library.

*Polish version: [README.pl.md](docs/README.pl.md).*

1. [Problem](#1-problem)
2. [Changes from the preliminary design](#2-changes-from-the-preliminary-design)
3. [Project structure](#3-project-structure)
4. [User guide](#4-user-guide)
5. [Formats](#5-formats)
6. [SpMV kernels](#6-spmv-kernels)
7. [SpMM kernels](#7-spmm-kernels)
8. [Tests on the files in data/](#8-tests-on-the-files-in-data)
9. [Tests on generated data](#9-tests-on-generated-data)
10. [Summary](#10-summary)
11. [References](#11-references)

---

## 1. Problem

In SpMV, each nonzero costs 2 operations and 12 B of reads (value, column index, element of x). Run time
is therefore decided by memory, not by compute (*memory-bound*):

> time ≈ how many bytes we actually move / how efficiently we use the bandwidth

In a dense matrix the addresses follow from the code (`i * n + j`); in a sparse one they follow from the data
(`x[col[e]]`), and that is where all the difficulty comes from.

**How many bytes:**
- **format size:** COO takes 12 B per nonzero, CSR and CSC take 8 B, because the `row` array is replaced by the
  short `row_ptr`;
- **cache:** an element of x that is already in L2 does not come from memory a second time. This is why banded
  matrices are faster than random ones, and why bandwidth goes "above 100%" when the whole matrix fits in L2.

**How efficiently:**
- **coalesced reads:** memory serves data in 32 B chunks, so a warp reading neighbouring addresses uses the whole
  chunk, while a warp reading scattered addresses wastes most of it;
- **work distribution:** threads without work do not ask memory for anything, and a warp waits for the thread
  with the longest row;
- **`atomicAdd`:** additions to the same y[i] happen one after another.

Kernel time is measured with `cudaEvent` (average of 100 SpMV runs and 20 SpMM runs, after a warm-up).
% of theoretical bandwidth (*% peak*) = shortest possible time (minimum number of bytes / card bandwidth)
/ measured time.

---

## 2. Changes from the preliminary design

Preliminary design document (in Polish): [docs/dokumentacja_wstepna.pdf](docs/dokumentacja_wstepna.pdf).

- **The second matrix is sparse**, so SpMM was rewritten from scratch: the 4 variants from section 7 instead of
  32 × 8 blocks with a dense B.
- **C is dense**, because a product of sparse matrices fills in quickly (A 1% × B 10% gives C 63% full,
  MC2·MR2 gives a completely full C), and a dense C is computed in a single pass. It is written to the file in
  COO format. Cost: memory grows with n·p, so a very large and very sparse C will not fit.
- **cuSPARSE in SpMM is SpGEMM** (sparse C), because `cusparseSpMM` requires a dense B.
- **GFLOP/s in SpMM** is computed from the number of products a_ik·b_kj, not from 2·nnz·p (the formula for a
  dense B).
- **Input and output in text files** (`file` mode, format below), plus an optional `paramB`
  and running without arguments (all tests).

### File format

Text, numbers separated by commas, 0-based indices. The result is written in the same format,
with 4 decimal places.

```
matrix (COO)                                   vector
5, 4, 7        <- rows, columns, nonzeros      4         <- number of elements
0, 0, 1.0000   <- row, column, value           1.0000    <- the elements, zeros included
0, 3, -3.0000                                  2.0000
...                                            ...
```

Nonzeros must be sorted by row, and within a row by column. Spaces and Windows line endings (CRLF)
are fine. A malformed file is rejected with a message that gives the line number. The C file contains only
elements that are not zero when rounded to 4 decimal places.

---

## 3. Project structure

```
sparrow/
├── Makefile
├── README.md
├── data/        example_A, x, B.csv - small example, example_y, C.csv - its results computed by hand,
│                MC2, MR2, RND1, RND2.csv - test matrices
├── docs/        dokumentacja_wstepna.pdf - preliminary design (Polish),
│                dokumentacja_finalna.pdf - this document as a PDF (Polish)
├── results/     rtx5070.txt, t4.txt - full ./sparrow output on both cards
└── src/
```

The files in `src/` read like the path the data takes: generate or load → compute on the CPU → copy to the
GPU → our kernels and cuSPARSE → compare and time → save the result.

| role | files |
|---|---|
| data: formats, conversions, generator, files | `sparse_formats`, `matrix_generator`, `file_io` |
| CPU: reference result | `spmv_cpu`, `spmm_cpu` |
| GPU: copying and our kernels | `cpu_gpu_transfer`, `spmv_gpu`, `spmm_gpu` |
| library for comparison | `spmv_cusparse`, `spmm_cusparse` |
| plumbing: GPU resources and errors, measurements, command line | `gpu_resources`, `benchmark`, `main` |

---

## 4. User guide

### On gpunode3

Tested on gpunode3, the faculty GPU server (Tesla T4, CUDA 12.6): `make` works without any changes and the
full test suite passes (output in `results/t4.txt`). After copying the package to gpunode3:

```bash
unzip package_name.zip                  # unpacks into the sparrow/ directory
cd sparrow
make
./sparrow                               # all tests
```

### Building in general

Requirements: an NVIDIA GPU, the CUDA Toolkit (`nvcc`; cuSPARSE is part of the toolkit), `make`, g++. Nothing
is downloaded from the internet.

```bash
make                                        # compiles for the GPU it runs on (-arch=native)
make NVCC=/usr/local/cuda-12.6/bin/nvcc     # when nvcc is not on PATH
```

### Usage

From the project directory (paths to `data/`):

```bash
./sparrow                                                    # all tests (sections 8 and 9)
./sparrow operation format matrix_type n m param p [paramB]  # a single run on random data
./sparrow spmv format file A_file x_file y_file              # y = A·x from files, result to y_file
./sparrow spmm format file A_file B_file C_file              # C = A·B from files, result to C_file
```

| argument | meaning |
|---|---|
| `operation` | `spmv` (y = A·x) or `spmm` (C = A·B) |
| `format` | `coo`, `csr`, `csc` or `all`: which kernels to run (and cuSPARSE on the same format) |
| `matrix_type` | `random`: `param` is the density, 0 < d ≤ 1; `banded`: `param` is the band half-width k ≥ 0 (nonzeros where \|i - j\| ≤ k) |
| `n m` | A has n rows and m columns |
| `p` | SpMM: B is m × p; SpMV: unused, pass 0 |
| `paramB` | SpMM only, optional: density or band of B (defaults to that of A) |
| `A_file`, `x_file`, `B_file` | input files (format in section 2) |
| `y_file`, `C_file` | output file (created or overwritten): the result of our kernel, checked against the CPU |

Examples:

```bash
./sparrow spmv all banded 200000 200000 2 0
./sparrow spmm csr random 100000 1000 0.01 1000 0.1
./sparrow spmm all file data/RND1.csv data/RND2.csv C.csv
./sparrow > output.txt                                       # save the whole output to a file
```

On a wrong invocation the program prints what is wrong and the correct syntax.

### What the program prints

A description of the data, the time of each stage (generating or loading, conversions, CPU, copying to the GPU
and back, writing the file), the result of checking each variant against the CPU, and a table: time, GFLOP/s,
GB/s, % of theoretical bandwidth, speedup over the CPU.

### Correctness, errors, limits

- The result of every variant is compared with the CPU within a small tolerance (the GPU sums in a different
  order). Values are `float` (about 7 digits), so for results in the thousands the 4th decimal place is at the
  limit of precision.
- Every CUDA and cuSPARSE call is checked; on an error the program prints where it happened, frees all GPU
  memory and exits.
- The program rejects, with a message, a generated A or B with more than 200M nonzeros (about 6 GB) and a dense
  C with more than 250M elements (1 GB, also for data from files), so that data that is too large does not crash
  it halfway through.

---

## 5. Formats

Each format is a few separate arrays (*Structure of Arrays*). cuSPARSE uses the same layout, so it gets our
arrays without copying. Indices are `int`, values are `float`. Example: `data/example_A.csv` (5 × 4, row 3 empty):

```
        [ 1.0   .    .  -3.0 ]
        [  .    .   2.0   .  ]
    A = [ 1.5  4.0   .    .  ]
        [  .    .    .    .  ]
        [  .  -1.0   .   5.0 ]

COO  row     = 0 0 1 2 2 4 4         one triple (row, column, value) per nonzero,
     col     = 0 3 2 0 1 1 3         sorted by row
     val     = 1 -3 2 1.5 4 -1 5

CSR  row_ptr = 0 2 3 5 5 7           row i is positions row_ptr[i] .. row_ptr[i+1]-1
     col     = 0 3 2 0 1 1 3
     val     = 1 -3 2 1.5 4 -1 5

CSC  col_ptr = 0 2 4 5 7             the same, but by columns
     row     = 0 2 2 4 1 0 4
     val     = 1 1.5 4 -1 2 -3 5
```

---

## 6. SpMV kernels

| variant | work distribution | pro | con |
|---|---|---|---|
| COO | one thread per nonzero, `atomicAdd(&y[row], val * x[col])` | work split perfectly evenly, regardless of row lengths | every nonzero is an `atomicAdd`; with a long row many threads wait for the same y[i] |
| CSR scalar | one thread per row, the same loop as on the CPU | no `atomicAdd` (each thread writes its own y[i]); great for short rows | neighbouring threads read distant addresses (no coalescing); the warp waits for the longest row |
| CSR vector | one warp per row: thread l takes nonzeros l, l+32, l+64..., and at the end the 32 partial results are summed with `__shfl_down_sync` | the warp reads 32 neighbouring nonzeros at once, no `atomicAdd` | when a row is shorter than 32, most threads have no work |
| CSC | one thread per column: reads x[c] once and does an `atomicAdd` to y[row] for every nonzero in the column | x is read once and in order | `atomicAdd` and uncoalesced reads; few threads when there are few columns |

Blocks of 256 threads. In COO and CSC, y is zeroed before every run, and the zeroing counts towards the time.

---

## 7. SpMM kernels

A and B are sparse, C is dense. We use [Gustavson's](https://doi.org/10.1145/355791.355796) algorithm: row i
of C is the sum of rows of B weighted by the nonzeros of row i of A, C[i][:] = Σ_k a_ik · B[k][:]. It is SpMV
in which the number x[k] is replaced by the whole sparse row k of B. Whoever carries a whole row of B (or a
column of A) gets a warp, and its 32 threads split it as in CSR vector.

| variant | work distribution | pro | con |
|---|---|---|---|
| COO | one warp per nonzero a_ik; the threads split row k of B, found with binary search (COO has no `row_ptr`) | even work split, the most warps | `atomicAdd` to C and the search in B |
| CSR scalar | one thread per row i, loops as on the CPU | simple, no `atomicAdd` | one thread computes a whole row of C: no coalescing, few threads |
| CSR vector | one warp per row i; consecutive a_ik one after another, the threads split row k of B | coalesced reads, no `atomicAdd` (row i is written only by this warp) | short rows of B leave threads without work |
| CSC | one warp per nonzero b_kj, computing by columns: C[:,j] = Σ_k b_kj · A[:,k]; the threads split column k of A | mirror image of COO, even work split | `atomicAdd` and writes down a column of C, scattered across rows |

---

## 8. Tests on the files in data/

Times in this and the next section are for the RTX 5070, in ms; the shortest time in each row is in bold. The
same tests on the Tesla T4 (gpunode3) are described in the observations in section 9, and the full output from
both cards is in `results/`.

### Small example

A from section 5, x = (1, 2, 3, 4), B is 4 × 3, results computed by hand. A row of C is the sum of rows of B
weighted by the nonzeros of that row of A, e.g. row 0: 1·(1, 2, 0) − 3·(2, 0, −1) = (−5, 2, 3).

```
                                     y = A·x = (-11, 6, 9.5, 0, 18)
    [ 1.0  2.0   .  ]                          [ -5   2   3 ]
B = [  .   1.0   .  ]                          [  0   0   2 ]
    [  .    .   1.0 ]                C = A·B = [ 1.5  7   0 ]
    [ 2.0   .  -1.0 ]                          [  0   0   0 ]
                                               [ 10  -1  -5 ]
```

```bash
./sparrow spmv all file data/example_A.csv data/example_x.csv y.csv    # y.csv = data/example_y.csv
./sparrow spmm all file data/example_A.csv data/example_B.csv C.csv    # C.csv = data/example_C.csv
```

### MC2, MR2, RND1, RND2

```bash
mkdir -p results
./sparrow spmm all file data/MC2.csv data/MR2.csv results/MC2_MR2.csv
./sparrow spmm all file data/MR2.csv data/MC2.csv results/MR2_MC2.csv
./sparrow spmm all file data/RND1.csv data/RND2.csv results/RND1_RND2.csv
```

| product (nonzeros in the C file) | CPU | COO | CSR scalar | CSR vector | CSC | cuSPARSE |
|---|---|---|---|---|---|---|
| MC2·MR2 (1,048,576, all of C) | 0.36 | **0.013** | 0.280 | 0.014 | 0.031 | 0.525 |
| MR2·MC2 (1) | 0.10 | **0.008** | 0.172 | 0.191 | **0.008** | 0.127 |
| RND1·RND2 (96,726, 9%) | 0.19 | 0.021 | 0.081 | **0.012** | 0.015 | 0.175 |

- **MC2·MR2** (column times row): two matrices with 1024 nonzeros each give a completely dense C, every element
  3.75. CSR scalar is 20× slower than CSR vector, because a single thread writes a whole row of C.
- **MR2·MC2** (row times column): all 1024 products land in a single C[2][2] = 3840. CSR computes this one row
  with a single thread or warp, while COO and CSC spread it over 1024 warps and are about 20× faster, despite the
  `atomicAdd` to a single address. With uneven rows, splitting work by nonzeros wins.
- **RND1·RND2:** in 3 entries of C the products cancel out and the sum is 0, so the file has 96,726 nonzeros.
  cuSPARSE reports 96,729 in the output, because it counts every entry that received any product, including
  those that sum to 0.

The result files from the RTX 5070 and the T4 are byte-for-byte identical, and an independent computation with
exact fractions in Python agrees with them on every element.

---

## 9. Tests on generated data

Cards: RTX 5070 (48 SMs, 672 GB/s, 48 MB L2, CUDA 13.0) and Tesla T4 on gpunode3 (40 SMs, 320 GB/s, 4 MB L2,
CUDA 12.6). Single-threaded CPU. The tables show the RTX 5070; full output (GFLOP/s, GB/s, % peak, all stages):
`results/rtx5070.txt` and `results/t4.txt`. All 127 checks pass on both cards.

cuSPARSE is run on our arrays in every format (in the output: cuSPARSE COO, CSR, CSC); the SpMV tables show the
CSR version. In SpMM, cuSPARSE is SpGEMM, which produces a sparse C.

> **A note on the comparison with cuSPARSE.** Our matrices are regular (rows of similar length), which is the
> easy case for simple kernels, and in SpMV everyone hits the same bandwidth wall. On matrices with a few very
> long rows, cuSPARSE, which splits work by the number of nonzeros, would most likely win.

**SpMV, random A, 500,000 × 500,000**

| nonzeros / row | CPU | COO | CSR scalar | CSR vector | CSC | cuSPARSE |
|---|---|---|---|---|---|---|
| 3 | 3.5 | 0.039 | **0.035** | 0.167 | 0.036 | 0.057 |
| 9 | 5.0 | 0.143 | 0.111 | 0.179 | **0.109** | 0.152 |
| 17 | 6.6 | 0.367 | 0.223 | 0.258 | **0.205** | 0.250 |
| 33 | 10.5 | 1.101 | 0.491 | **0.374** | 0.433 | 0.478 |
| 65 | 18.5 | 3.190 | 1.083 | **0.699** | 0.932 | 0.931 |

**SpMV, banded A, 500,000 × 500,000, band half-width k**

| k (nonzeros / row) | CPU | COO | CSR scalar | CSR vector | CSC | cuSPARSE |
|---|---|---|---|---|---|---|
| 1 (3) | 0.6 | 0.014 | **0.010** | 0.149 | **0.010** | 0.018 |
| 4 (9) | 1.7 | 0.103 | **0.019** | 0.148 | 0.024 | 0.066 |
| 8 (17) | 3.4 | 0.297 | 0.132 | 0.304 | 0.133 | **0.126** |
| 16 (33) | 5.3 | 0.835 | 0.247 | 0.363 | 0.267 | **0.237** |
| 32 (65) | 11.2 | 2.271 | 0.576 | 0.462 | 0.662 | **0.416** |

**SpMM, A 100,000 × 1000 (1M nonzeros) × random B 1000 × 1000**

| B: nonzeros / row (fill of C) | CPU | COO | CSR scalar | CSR vector | CSC | cuSPARSE |
|---|---|---|---|---|---|---|
| 1 (1%) | 30 | 1.46 | 1.05 | 0.98 | 1.03 | **0.23** |
| 10 (10%) | 48 | 1.95 | 4.79 | **1.82** | 3.90 | 2.09 |
| 100 (63%) | 78 | 2.93 | 21.35 | **2.49** | 5.77 | 33.70 |

**SpMM, banded A and B, 10,000 × 10,000**

| k (fill of C) | CPU | COO | CSR scalar | CSR vector | CSC | cuSPARSE |
|---|---|---|---|---|---|---|
| 1 (0.05%) | 23 | 0.72 | 0.68 | 0.65 | 0.71 | **0.13** |
| 8 (0.3%) | 25 | 0.97 | 0.73 | 0.66 | 0.86 | **0.25** |
| 32 (1.3%) | 37 | 1.88 | 2.39 | **0.95** | 2.60 | 4.64 |

**Observations**

1. **GPU vs CPU.** Our best kernel is 20–100× faster than the CPU, but copying takes longer than computing:
   sending A (CSR) to the GPU costs 20–100 SpMV runs, and downloading the dense C (400 MB) about 180 ms. The GPU
   pays off when the data stays on the card for many operations.
2. **Scalar vs vector.** With short rows, one thread per row wins (CSR scalar, and here CSC too); with long rows,
   CSR vector wins: at 3 nonzeros per row CSR vector is 5× slower, because 29 of 32 threads have no work. The
   crossover is around the warp size: 17–33 nonzeros per row for random matrices, 33–65 for banded ones (the
   same conclusion as Bell and Garland).
3. **Band.** At 17–65 nonzeros per row, a banded matrix is usually 1.2–2.2× faster than a random one, because
   neighbouring rows read the same elements of x from cache. At k ≤ 4 the whole matrix fits in the 48 MB L2 and
   the program reports more than 100% of peak.
4. **SpMM vs cuSPARSE.** When there are few products, cuSPARSE is 2.5–5× faster; when there are many, we win
   (B with 100 per row: 13×). Our kernels have a floor of about 0.7 ms (zeroing the 400 MB dense C), but each
   product is cheap, because its position in C is known immediately. cuSPARSE merges every product into a sparse
   result row, so it loses even when C is only 1.3% full (k = 32: 4.64 ms vs our 0.95 ms).
5. **T4 (gpunode3).** Everything is slower, and the differences between the cards come mainly from the 12×
   smaller L2 (4 MB instead of 48 MB):
   - kernels with coalesced reads (CSR vector with long rows, cuSPARSE) are about 2–3.5× slower, i.e. a bit more
     than the bandwidth ratio (2.1×);
   - those with scattered access lose much more: CSC at 65 nonzeros per row takes 17.5 ms vs 2.2 ms for CSR
     vector, and the scalar / vector crossover moves to 9–17 nonzeros;
   - in SpMM with a random B (10 and 100 per row) our best variant is COO, at 100 per row 2.3× faster than CSR
     vector. Most likely CSR vector, which does `+=` (reads C), waits for rows of C that do not fit in L2, while
     the `atomicAdd` in COO goes to memory without waiting (we did not verify this with a profiler);
   - on the matrices from `data/` the fastest variants are the same as on the RTX.

---

## 10. Summary

**Correctness.** `./sparrow` runs 127 checks against the CPU on 21 data sets, including the files from `data/`
and edge cases (an empty row, non-square matrices, C completely dense or with a single nonzero). All of them pass
on the RTX 5070 and on the T4, and `compute-sanitizer` reports no memory errors or leaks.

**Performance.** The kernels are the basic versions: SpMV following Bell and Garland, SpMM is the same logic on
a sparse B. Our best SpMV kernels reach about 55–85% of memory bandwidth on the RTX, cuSPARSE up to 95%. Since
SpMV is memory-bound, cuSPARSE cannot be much faster than us on regular matrices. In SpMM we win when there are
many products and lose when there are few.

---

## 11. References

- K. Kaczmarski, *Procesory graficzne w zastosowaniach obliczeniowych* (GPUs in computing applications), lecture
  slides, MiNI, Warsaw University of Technology, winter semester 2026/2027.
- N. Bell, M. Garland, *Implementing Sparse Matrix-Vector Multiplication on Throughput-Oriented Processors*,
  SC'09, 2009.
- F. G. Gustavson, *Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted Transposition*,
  ACM TOMS 4(3), 1978: https://doi.org/10.1145/355791.355796
- W. Hwu, D. Kirk, I. El Hajj, *Programming Massively Parallel Processors*, 5th ed., chapter *Sparse matrix
  computation*.
- NVIDIA, *cuSPARSE Library*: https://docs.nvidia.com/cuda/cusparse/
