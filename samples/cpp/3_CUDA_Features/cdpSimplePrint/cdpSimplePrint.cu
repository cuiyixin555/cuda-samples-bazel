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
 * PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "cdpSimplePrint.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

__device__ int g_printed_blocks = 0;

__global__ void print_tree(int depth, int max_depth, int parent_id) {
  if (threadIdx.x != 0) return;
  const int block_id = atomicAdd(&g_printed_blocks, 1);
  char indent[24];
  const int indentation = depth * 2 < 23 ? depth * 2 : 23;
  for (int i = 0; i < indentation; ++i) indent[i] = ' ';
  indent[indentation] = '\0';
  if (depth == 0) {
    printf("block %d: launched by the host\n", block_id);
  } else {
    printf("%sblock %d: child of block %d at depth %d\n", indent, block_id,
           parent_id, depth);
  }
  if (depth + 1 < max_depth) {
    print_tree<<<2, 1>>>(depth + 1, max_depth, block_id);
  }
}

int select_device() {
  int count = 0;
  cudaError_t status = cudaGetDeviceCount(&count);
  if (status == cudaErrorNoDevice || (status == cudaSuccess && count == 0)) {
    std::fprintf(stderr, "SKIP: no CUDA device is available\n");
    return 77;
  }
  if (status != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDeviceCount: %s\n", cudaGetErrorString(status));
    return 1;
  }
  int device = 0;
  status = cudaGetDevice(&device);
  if (status != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDevice: %s\n", cudaGetErrorString(status));
    return 1;
  }
  cudaDeviceProp properties{};
  status = cudaGetDeviceProperties(&properties, device);
  if (status != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDeviceProperties: %s\n", cudaGetErrorString(status));
    return 1;
  }
  if (properties.major < 3 ||
      (properties.major == 3 && properties.minor < 5)) {
    std::fprintf(stderr, "SKIP: CUDA Dynamic Parallelism needs compute "
                         "capability 3.5 or newer (found %d.%d)\n",
                 properties.major, properties.minor);
    return 77;
  }
  return 0;
}

}  // namespace

int cdp_simple_print::run(int argc, char** argv) {
  int max_depth = 3;
  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "depth=", 6) == 0) {
      char* end = nullptr;
      const long parsed = std::strtol(argv[i] + 6, &end, 10);
      if (*end != '\0' || parsed < 1 || parsed > 8) {
        std::fprintf(stderr, "depth must be an integer from 1 through 8\n");
        return 1;
      }
      max_depth = static_cast<int>(parsed);
    } else if (std::strcmp(argv[i], "--help") == 0 ||
               std::strcmp(argv[i], "-h") == 0) {
      std::printf("Usage: %s [depth=1..8]\n", argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
      return 1;
    }
  }

  const int device_status = select_device();
  if (device_status != 0) return device_status;
  cudaError_t status = cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 1 << 20);
  if (status != cudaSuccess) {
    std::fprintf(stderr, "cudaDeviceSetLimit: %s\n", cudaGetErrorString(status));
    return 1;
  }
  const int zero = 0;
  status = cudaMemcpyToSymbol(g_printed_blocks, &zero, sizeof(zero));
  if (status != cudaSuccess) {
    std::fprintf(stderr, "cudaMemsetToSymbol: %s\n", cudaGetErrorString(status));
    return 1;
  }
  std::printf("Device-launched print tree (depth %d):\n", max_depth);
  print_tree<<<1, 1>>>(0, max_depth, -1);
  status = cudaGetLastError();
  if (status == cudaSuccess) status = cudaDeviceSynchronize();
  int printed = 0;
  if (status == cudaSuccess) {
    status = cudaMemcpyFromSymbol(&printed, g_printed_blocks, sizeof(printed));
  }
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA Dynamic Parallelism failed: %s\n",
                 cudaGetErrorString(status));
    return 1;
  }
  const int expected = (1 << max_depth) - 1;
  if (printed != expected) {
    std::fprintf(stderr, "FAIL: expected %d device print records, got %d\n",
                 expected, printed);
    return 1;
  }
  std::printf("PASS: observed %d device-launched blocks\n", printed);
  return 0;
}
