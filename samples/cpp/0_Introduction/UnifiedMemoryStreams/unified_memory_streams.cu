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
#include "unified_memory_streams.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <new>
#include <system_error>
#include <thread>
#include <vector>

namespace {
constexpr int kWorkers = 4;
constexpr int kTasks = 12;

bool cuda_check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}
bool blas_check(cublasStatus_t status, const char* operation) {
  if (status == CUBLAS_STATUS_SUCCESS) return true;
  std::cerr << operation << " failed with cuBLAS status " << status << '\n';
  return false;
}
struct Task {
  int size = 0;
  double* matrix = nullptr;
  double* vector = nullptr;
  double* result = nullptr;
};
struct Worker {
  cudaStream_t host_stream = nullptr;
  cudaStream_t gpu_stream = nullptr;
  cublasHandle_t blas = nullptr;
};
class Resources {
 public:
  ~Resources() { release(); }
  bool release() {
    bool ok = true;
    for (Worker& worker : workers) {
      if (worker.gpu_stream)
        ok = cuda_check(cudaStreamSynchronize(worker.gpu_stream), "cudaStreamSynchronize(gpu)") && ok;
      if (worker.host_stream)
        ok = cuda_check(cudaStreamSynchronize(worker.host_stream), "cudaStreamSynchronize(host)") && ok;
    }
    for (Task& task : tasks) {
      if (task.result) { ok = cuda_check(cudaFree(task.result), "cudaFree(result)") && ok; task.result = nullptr; }
      if (task.vector) { ok = cuda_check(cudaFree(task.vector), "cudaFree(vector)") && ok; task.vector = nullptr; }
      if (task.matrix) { ok = cuda_check(cudaFree(task.matrix), "cudaFree(matrix)") && ok; task.matrix = nullptr; }
    }
    for (Worker& worker : workers) {
      if (worker.blas) { ok = blas_check(cublasDestroy(worker.blas), "cublasDestroy") && ok; worker.blas = nullptr; }
      if (worker.gpu_stream) {
        ok = cuda_check(cudaStreamDestroy(worker.gpu_stream), "cudaStreamDestroy(gpu)") && ok;
        worker.gpu_stream = nullptr;
      }
      if (worker.host_stream) {
        ok = cuda_check(cudaStreamDestroy(worker.host_stream), "cudaStreamDestroy(host)") && ok;
        worker.host_stream = nullptr;
      }
    }
    return ok;
  }
  std::array<Task, kTasks> tasks{};
  std::array<Worker, kWorkers> workers{};
};

bool attach(cudaStream_t stream, Task& task, unsigned int mode) {
  return cuda_check(cudaStreamAttachMemAsync(stream, task.matrix, 0, mode), "cudaStreamAttachMemAsync(matrix)") &&
         cuda_check(cudaStreamAttachMemAsync(stream, task.vector, 0, mode), "cudaStreamAttachMemAsync(vector)") &&
         cuda_check(cudaStreamAttachMemAsync(stream, task.result, 0, mode), "cudaStreamAttachMemAsync(result)");
}
}  // namespace

namespace unified_memory_streams {
int run_demo() {
  int device = 0, managed = 0;
  if (!cuda_check(cudaGetDevice(&device), "cudaGetDevice") ||
      !cuda_check(cudaDeviceGetAttribute(&managed, cudaDevAttrManagedMemory, device), "cudaDeviceGetAttribute"))
    return EXIT_FAILURE;
  if (!managed) { std::cout << "SKIP: managed memory is unsupported\n"; return 77; }
  Resources r;
  for (int i = 0; i < kTasks; ++i) {
    Task& task = r.tasks[i];
    task.size = i % 2 == 0 ? 64 : 128;
    const std::size_t n = task.size;
    if (!cuda_check(cudaMallocManaged(&task.matrix, n * n * sizeof(double), cudaMemAttachHost),
                    "cudaMallocManaged(matrix)") ||
        !cuda_check(cudaMallocManaged(&task.vector, n * sizeof(double), cudaMemAttachHost),
                    "cudaMallocManaged(vector)") ||
        !cuda_check(cudaMallocManaged(&task.result, n * sizeof(double), cudaMemAttachHost),
                    "cudaMallocManaged(result)")) return EXIT_FAILURE;
    for (std::size_t j = 0; j < n * n; ++j) task.matrix[j] = static_cast<double>(j % 7) / 8.0;
    for (std::size_t j = 0; j < n; ++j) { task.vector[j] = static_cast<double>(j % 5) / 4.0; task.result[j] = 0; }
  }
  for (Worker& worker : r.workers) {
    if (!cuda_check(cudaStreamCreateWithFlags(&worker.host_stream, cudaStreamNonBlocking),
                    "cudaStreamCreate(host)") ||
        !cuda_check(cudaStreamCreateWithFlags(&worker.gpu_stream, cudaStreamNonBlocking),
                    "cudaStreamCreate(gpu)") ||
        !blas_check(cublasCreate(&worker.blas), "cublasCreate") ||
        !blas_check(cublasSetStream(worker.blas, worker.gpu_stream), "cublasSetStream"))
      return EXIT_FAILURE;
  }
  std::atomic<int> next{0};
  std::atomic<bool> failed{false};
  std::vector<std::thread> threads;
  try {
    threads.reserve(kWorkers);
    for (int id = 0; id < kWorkers; ++id) {
      threads.emplace_back([&, id] {
        if (!cuda_check(cudaSetDevice(device), "cudaSetDevice(worker)")) { failed = true; return; }
        Worker& worker = r.workers[id];
        for (;;) {
          const int index = next.fetch_add(1);
          if (index >= kTasks || failed.load()) break;
          Task& task = r.tasks[index];
          if (task.size < 100) {
            if (!attach(worker.host_stream, task, cudaMemAttachHost) ||
                !cuda_check(cudaStreamSynchronize(worker.host_stream), "cudaStreamSynchronize(host)")) {
              failed = true; break;
            }
            for (int row = 0; row < task.size; ++row) {
              double sum = 0;
              for (int col = 0; col < task.size; ++col)
                sum += task.matrix[row + col * task.size] * task.vector[col];
              task.result[row] = sum;
            }
          } else {
            const double alpha = 1.0, beta = 0.0;
            if (!attach(worker.gpu_stream, task, cudaMemAttachSingle) ||
                !blas_check(cublasDgemv(worker.blas, CUBLAS_OP_N, task.size, task.size, &alpha,
                                        task.matrix, task.size, task.vector, 1, &beta, task.result, 1),
                            "cublasDgemv")) {
              failed = true; break;
            }
          }
        }
      });
    }
  } catch (const std::system_error& error) {
    std::cerr << "Cannot create worker thread: " << error.what() << '\n';
    failed = true;
  } catch (const std::bad_alloc&) {
    std::cerr << "Cannot allocate worker threads\n";
    failed = true;
  }
  for (std::thread& thread : threads) thread.join();
  for (Worker& worker : r.workers)
    if (!cuda_check(cudaStreamSynchronize(worker.gpu_stream), "cudaStreamSynchronize(gpu)")) failed = true;
  if (!failed.load()) {
    for (int i = 0; i < kTasks && !failed.load(); ++i) {
      const Task& task = r.tasks[i];
      for (int row = 0; row < task.size; ++row) {
        double expected = 0;
        for (int col = 0; col < task.size; ++col)
          expected += task.matrix[row + col * task.size] * task.vector[col];
        if (!std::isfinite(task.result[row]) || std::fabs(task.result[row] - expected) > 1e-10) {
          std::cerr << "Mismatch in task " << i << " at row " << row << '\n';
          failed = true; break;
        }
      }
    }
  }
  bool ok = !failed.load();
  ok = r.release() && ok;
  if (ok) std::cout << "Verified " << kTasks / 2 << " host and " << kTasks / 2 << " GPU tasks\n";
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
}  // namespace unified_memory_streams
