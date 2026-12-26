// gfx906 port: cuBLAS names -> hipBLAS (rocBLAS/Tensile backend; no tensor ops on gfx906, the math-mode setter is harmless)
#pragma once
#include "gfx906_compat.h"
#ifndef HIPBLAS_V2
#define HIPBLAS_V2 1
#endif
#include <hipblas/hipblas.h>
#define cublasHandle_t hipblasHandle_t
#define cublasStatus_t hipblasStatus_t
#define cublasGemmAlgo_t hipblasGemmAlgo_t
#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasSetStream hipblasSetStream
#define cublasSetMathMode(h, m) HIPBLAS_STATUS_SUCCESS   /* gfx906 has no tensor-op math mode */
#define cublasGemmEx hipblasGemmEx
#define cublasSgemm hipblasSgemm
// m5n calls cublasHgemm with alpha/beta (its call matches hipblasHgemm's 14-arg signature; CUDA's cublasHgemm
// takes none — the engine's call site passes &one/&zero as __half). hipblasHalf is a distinct unsigned-short
// typedef, so bridge through void* — __half and hipblasHalf are both 16-bit half storage, the cast is bit-exact.
inline hipblasStatus_t fnx_hgemm(hipblasHandle_t h, hipblasOperation_t ta, hipblasOperation_t tb, int m, int n, int k,
                                 const void* alpha, const void* A, int lda, const void* B, int ldb,
                                 const void* beta, void* C, int ldc) {
    return hipblasHgemm(h, ta, tb, m, n, k, (const hipblasHalf*) alpha, (const hipblasHalf*) A, lda,
                        (const hipblasHalf*) B, ldb, (const hipblasHalf*) beta, (hipblasHalf*) C, ldc);
}
#define cublasHgemm fnx_hgemm   /* m5n's FP16-read opt-in path (M5N_HG=0) */
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define CUBLAS_GEMM_ALGO1 HIPBLAS_GEMM_DEFAULT   /* explicit-algo selection does not exist in rocBLAS: default heuristics */
#define CUBLAS_GEMM_ALGO4 HIPBLAS_GEMM_DEFAULT
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_32F HIP_R_32F
