/* Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

#include "simple_assert.h"

#include <cuda_runtime.h>

#include <cassert>
#include <cstdlib>
#include <iostream>

namespace {

__global__ void assert_index_below(int limit) {
  const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
  assert(index < static_cast<unsigned int>(limit));
}

}  // namespace

namespace simple_assert {

int run_demo() {
  assert_index_below<<<2, 32>>>(60);
  const cudaError_t launch = cudaGetLastError();
  if (launch != cudaSuccess) {
    std::cerr << "Kernel launch failed: " << cudaGetErrorString(launch) << '\n';
    return EXIT_FAILURE;
  }
  const cudaError_t result = cudaDeviceSynchronize();
  if (result != cudaErrorAssert) {
    std::cerr << "Expected cudaErrorAssert, got: " << cudaGetErrorString(result)
              << '\n';
    return EXIT_FAILURE;
  }
  std::cout << "Device assertion detected as expected\nTest PASSED\n";
  return EXIT_SUCCESS;
}

}  // namespace simple_assert
