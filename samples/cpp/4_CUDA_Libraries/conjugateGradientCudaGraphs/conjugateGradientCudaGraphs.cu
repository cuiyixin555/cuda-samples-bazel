/* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "conjugateGradientCudaGraphs.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusparse.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {
constexpr int kSize = 128;
constexpr int kMaxIterations = 256;
constexpr double kTolerance = 1.0e-10;

bool check(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess) {
        return true;
    }
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    return false;
}

bool check(cublasStatus_t status, const char *operation)
{
    if (status == CUBLAS_STATUS_SUCCESS) {
        return true;
    }
    std::fprintf(stderr, "%s: cuBLAS status %d\n", operation, static_cast<int>(status));
    return false;
}

bool check(cusparseStatus_t status, const char *operation)
{
    if (status == CUSPARSE_STATUS_SUCCESS) {
        return true;
    }
    std::fprintf(stderr, "%s: cuSPARSE status %d\n", operation, static_cast<int>(status));
    return false;
}

__global__ void update_alpha(const float *rho, const float *p_ap, float *alpha)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *alpha = *p_ap > 1.0e-30f ? *rho / *p_ap : 0.0f;
    }
}

__global__ void negate_scalar(const float *value, float *negative_value)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *negative_value = -*value;
    }
}

__global__ void update_beta(const float *rho_new, const float *rho, float *beta)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *beta = *rho > 1.0e-30f ? *rho_new / *rho : 0.0f;
    }
}

std::vector<double> cpu_reference()
{
    std::vector<double> x(kSize, 0.0), r(kSize, 1.0), p(kSize, 1.0), ap(kSize);
    double rr = kSize;
    for (int iteration = 0; iteration < kMaxIterations && rr > kTolerance; ++iteration) {
        for (int i = 0; i < kSize; ++i) {
            ap[i] = 4.0 * p[i] - (i > 0 ? p[i - 1] : 0.0) -
                    (i + 1 < kSize ? p[i + 1] : 0.0);
        }
        double pap = 0.0;
        for (int i = 0; i < kSize; ++i) pap += p[i] * ap[i];
        const double alpha = rr / pap;
        double next_rr = 0.0;
        for (int i = 0; i < kSize; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            next_rr += r[i] * r[i];
        }
        if (next_rr <= kTolerance) break;
        const double beta = next_rr / rr;
        for (int i = 0; i < kSize; ++i) p[i] = r[i] + beta * p[i];
        rr = next_rr;
    }
    return x;
}
}  // namespace

int run_conjugate_gradient_cuda_graphs()
{
    int device_count = 0;
    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status == cudaErrorNoDevice || device_status == cudaErrorInsufficientDriver ||
        (device_status == cudaSuccess && device_count == 0)) {
        std::puts("SKIP: no CUDA device is available for CUDA Graph CG");
        return 77;
    }
    if (!check(device_status, "cudaGetDeviceCount")) {
        return 1;
    }

    const int nonzeros = 3 * kSize - 2;
    std::vector<int> row_offsets(kSize + 1);
    std::vector<int> columns(nonzeros);
    std::vector<float> values(nonzeros);
    for (int row = 0, offset = 0; row < kSize; ++row) {
        row_offsets[row] = offset;
        if (row > 0) {
            columns[offset] = row - 1;
            values[offset++] = -1.0f;
        }
        columns[offset] = row;
        values[offset++] = 4.0f;
        if (row + 1 < kSize) {
            columns[offset] = row + 1;
            values[offset++] = -1.0f;
        }
    }
    row_offsets[kSize] = nonzeros;

    int *d_row_offsets = nullptr, *d_columns = nullptr;
    float *d_values = nullptr, *d_x = nullptr, *d_r = nullptr, *d_p = nullptr, *d_ap = nullptr;
    float *d_rho = nullptr, *d_rho_new = nullptr, *d_p_ap = nullptr;
    float *d_alpha = nullptr, *d_negative_alpha = nullptr, *d_beta = nullptr, *d_one = nullptr;
    void *workspace = nullptr;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    cublasHandle_t blas = nullptr;
    cusparseHandle_t sparse = nullptr;
    cusparseSpMatDescr_t matrix = nullptr;
    cusparseDnVecDescr_t vector_p = nullptr, vector_ap = nullptr;

    const std::size_t vector_bytes = kSize * sizeof(float);
    bool ok =
        check(cudaStreamCreate(&stream), "cudaStreamCreate") &&
        check(cudaMalloc(&d_row_offsets, (kSize + 1) * sizeof(int)), "cudaMalloc(row offsets)") &&
        check(cudaMalloc(&d_columns, nonzeros * sizeof(int)), "cudaMalloc(columns)") &&
        check(cudaMalloc(&d_values, nonzeros * sizeof(float)), "cudaMalloc(values)") &&
        check(cudaMalloc(&d_x, vector_bytes), "cudaMalloc(x)") &&
        check(cudaMalloc(&d_r, vector_bytes), "cudaMalloc(r)") &&
        check(cudaMalloc(&d_p, vector_bytes), "cudaMalloc(p)") &&
        check(cudaMalloc(&d_ap, vector_bytes), "cudaMalloc(Ap)") &&
        check(cudaMalloc(&d_rho, sizeof(float)), "cudaMalloc(rho)") &&
        check(cudaMalloc(&d_rho_new, sizeof(float)), "cudaMalloc(rho new)") &&
        check(cudaMalloc(&d_p_ap, sizeof(float)), "cudaMalloc(pAp)") &&
        check(cudaMalloc(&d_alpha, sizeof(float)), "cudaMalloc(alpha)") &&
        check(cudaMalloc(&d_negative_alpha, sizeof(float)), "cudaMalloc(negative alpha)") &&
        check(cudaMalloc(&d_beta, sizeof(float)), "cudaMalloc(beta)") &&
        check(cudaMalloc(&d_one, sizeof(float)), "cudaMalloc(one)") &&
        check(cublasCreate(&blas), "cublasCreate") &&
        check(cusparseCreate(&sparse), "cusparseCreate") &&
        check(cublasSetStream(blas, stream), "cublasSetStream") &&
        check(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_DEVICE), "cublasSetPointerMode") &&
        check(cusparseSetStream(sparse, stream), "cusparseSetStream") &&
        check(cusparseSetPointerMode(sparse, CUSPARSE_POINTER_MODE_HOST), "cusparseSetPointerMode");

    const float one = 1.0f;
    const float zero = 0.0f;
    std::vector<float> initial(kSize, one);
    std::vector<float> initial_x(kSize, zero);
    std::size_t workspace_bytes = 0;
    if (ok) {
        ok = check(cusparseCreateCsr(&matrix, kSize, kSize, nonzeros,
                                     d_row_offsets, d_columns, d_values,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F),
                   "cusparseCreateCsr") &&
             check(cusparseCreateDnVec(&vector_p, kSize, d_p, CUDA_R_32F), "cusparseCreateDnVec(p)") &&
             check(cusparseCreateDnVec(&vector_ap, kSize, d_ap, CUDA_R_32F), "cusparseCreateDnVec(Ap)") &&
             check(cusparseSpMV_bufferSize(sparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                           &one, matrix, vector_p, &zero, vector_ap,
                                           CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT,
                                           &workspace_bytes),
                   "cusparseSpMV_bufferSize");
    }
    if (ok && workspace_bytes > 0) {
        ok = check(cudaMalloc(&workspace, workspace_bytes), "cudaMalloc(SpMV workspace)");
    }
    if (ok) {
        ok = check(cudaMemcpyAsync(d_row_offsets, row_offsets.data(),
                                   (kSize + 1) * sizeof(int), cudaMemcpyHostToDevice, stream),
                   "copy row offsets") &&
             check(cudaMemcpyAsync(d_columns, columns.data(),
                                   nonzeros * sizeof(int), cudaMemcpyHostToDevice, stream),
                   "copy columns") &&
             check(cudaMemcpyAsync(d_values, values.data(),
                                   nonzeros * sizeof(float), cudaMemcpyHostToDevice, stream),
                   "copy values") &&
             check(cudaMemcpyAsync(d_x, initial_x.data(), vector_bytes, cudaMemcpyHostToDevice, stream),
                   "initialize x") &&
             check(cudaMemcpyAsync(d_r, initial.data(), vector_bytes, cudaMemcpyHostToDevice, stream),
                   "initialize r") &&
             check(cudaMemcpyAsync(d_p, initial.data(), vector_bytes, cudaMemcpyHostToDevice, stream),
                   "initialize p") &&
             check(cudaMemcpyAsync(d_one, &one, sizeof(float), cudaMemcpyHostToDevice, stream),
                   "initialize scalar") &&
             check(cublasSdot(blas, kSize, d_r, 1, d_r, 1, d_rho), "initial cublasSdot") &&
             check(cudaStreamSynchronize(stream), "initialize solver state");
    }

    bool capture_active = false;
    if (ok) {
        ok = check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "cudaStreamBeginCapture");
        capture_active = ok;
    }
    if (ok) {
        ok =
            check(cusparseSpMV(sparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &one,
                               matrix, vector_p, &zero, vector_ap, CUDA_R_32F,
                               CUSPARSE_SPMV_ALG_DEFAULT, workspace),
                  "cusparseSpMV") &&
            check(cublasSdot(blas, kSize, d_p, 1, d_ap, 1, d_p_ap), "cublasSdot(p,Ap)");
    }
    if (ok) {
        update_alpha<<<1, 1, 0, stream>>>(d_rho, d_p_ap, d_alpha);
        ok = check(cudaGetLastError(), "update alpha launch") &&
             check(cublasSaxpy(blas, kSize, d_alpha, d_p, 1, d_x, 1), "cublasSaxpy(x)") ;
    }
    if (ok) {
        negate_scalar<<<1, 1, 0, stream>>>(d_alpha, d_negative_alpha);
        ok = check(cudaGetLastError(), "negate alpha launch") &&
             check(cublasSaxpy(blas, kSize, d_negative_alpha, d_ap, 1, d_r, 1), "cublasSaxpy(r)") &&
             check(cublasSdot(blas, kSize, d_r, 1, d_r, 1, d_rho_new), "cublasSdot(r,r)");
    }
    if (ok) {
        update_beta<<<1, 1, 0, stream>>>(d_rho_new, d_rho, d_beta);
        ok = check(cudaGetLastError(), "update beta launch") &&
             check(cublasSscal(blas, kSize, d_beta, d_p, 1), "cublasSscal(p)") &&
             check(cublasSaxpy(blas, kSize, d_one, d_r, 1, d_p, 1), "cublasSaxpy(p)") &&
             check(cudaMemcpyAsync(d_rho, d_rho_new, sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream),
                   "update rho");
    }
    if (capture_active) {
        const cudaError_t capture_status = cudaStreamEndCapture(stream, &graph);
        capture_active = false;
        if (!check(capture_status, "cudaStreamEndCapture")) {
            ok = false;
        }
    }
    if (ok) {
        ok = check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
                   "cudaGraphInstantiate");
    }
    for (int iteration = 0; ok && iteration < kMaxIterations; ++iteration) {
        ok = check(cudaGraphLaunch(executable, stream), "cudaGraphLaunch");
    }
    if (ok) {
        ok = check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    }

    std::vector<float> result(kSize);
    if (ok) {
        ok = check(cudaMemcpy(result.data(), d_x, vector_bytes, cudaMemcpyDeviceToHost),
                   "copy solution");
    }

    if (executable) cudaGraphExecDestroy(executable);
    if (graph) cudaGraphDestroy(graph);
    if (vector_ap) cusparseDestroyDnVec(vector_ap);
    if (vector_p) cusparseDestroyDnVec(vector_p);
    if (matrix) cusparseDestroySpMat(matrix);
    if (sparse) cusparseDestroy(sparse);
    if (blas) cublasDestroy(blas);
    if (stream) cudaStreamDestroy(stream);
    if (workspace) cudaFree(workspace);
    if (d_one) cudaFree(d_one);
    if (d_beta) cudaFree(d_beta);
    if (d_negative_alpha) cudaFree(d_negative_alpha);
    if (d_alpha) cudaFree(d_alpha);
    if (d_p_ap) cudaFree(d_p_ap);
    if (d_rho_new) cudaFree(d_rho_new);
    if (d_rho) cudaFree(d_rho);
    if (d_ap) cudaFree(d_ap);
    if (d_p) cudaFree(d_p);
    if (d_r) cudaFree(d_r);
    if (d_x) cudaFree(d_x);
    if (d_values) cudaFree(d_values);
    if (d_columns) cudaFree(d_columns);
    if (d_row_offsets) cudaFree(d_row_offsets);
    if (!ok) {
        return 1;
    }

    const auto reference = cpu_reference();
    double max_error = 0.0;
    for (int i = 0; i < kSize; ++i)
        max_error = std::max(max_error,
                             std::fabs(static_cast<double>(result[i]) - reference[i]));
    std::printf("cuBLAS/cuSPARSE CUDA Graph CG: max |x_gpu - x_cpu| = %.3e\n", max_error);
    return max_error < 2.0e-5 ? 0 : 1;
}
