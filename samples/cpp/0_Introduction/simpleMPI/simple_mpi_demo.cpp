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
#include "simple_mpi.h"
#include <mpi.h>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <new>
#include <string>
#include <vector>

namespace {
void check(int status, const char* operation) {
  if (status == MPI_SUCCESS) return;
  char text[MPI_MAX_ERROR_STRING];
  int length = 0;
  MPI_Error_string(status, text, &length);
  std::cerr << operation << " failed: " << std::string(text, length) << '\n';
  MPI_Abort(MPI_COMM_WORLD, status);
}
}  // namespace

int main(int argc, char** argv) {
  const int init = MPI_Init(&argc, &argv);
  if (init != MPI_SUCCESS) { std::cerr << "MPI_Init failed: " << init << '\n'; return EXIT_FAILURE; }
  check(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN), "MPI_Comm_set_errhandler");
  int rank = 0, size = 0, local_rank = 0;
  check(MPI_Comm_rank(MPI_COMM_WORLD, &rank), "MPI_Comm_rank");
  check(MPI_Comm_size(MPI_COMM_WORLD, &size), "MPI_Comm_size");
  MPI_Comm local;
  check(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local),
        "MPI_Comm_split_type");
  check(MPI_Comm_rank(local, &local_rank), "MPI_Comm_rank(local)");
  check(MPI_Comm_free(&local), "MPI_Comm_free");
  constexpr int count = 65539;
  try {
    std::vector<float> input;
    std::vector<float> data(count);
    double expected_sum = 0;
    if (rank == 0) {
      input.resize(static_cast<std::size_t>(size) * count);
      for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(i % 997) / 997.0f;
        expected_sum += std::sqrt(static_cast<double>(input[i]));
      }
    }
    check(MPI_Scatter(input.data(), count, MPI_FLOAT, data.data(), count, MPI_FLOAT,
                      0, MPI_COMM_WORLD), "MPI_Scatter");
    const std::vector<float> original = data;
    if (!simple_mpi::compute_gpu(data.data(), count, local_rank)) {
      std::cerr << "Rank " << rank << " GPU computation failed\n";
      MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
      return EXIT_FAILURE;
    }
    double local_sum = 0;
    for (int i = 0; i < count; ++i) {
      if (!std::isfinite(data[i]) || std::fabs(data[i] - std::sqrt(original[i])) > 1e-6f) {
        std::cerr << "Rank " << rank << " mismatch at element " << i << '\n';
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        return EXIT_FAILURE;
      }
      local_sum += data[i];
    }
    double total = 0;
    check(MPI_Reduce(&local_sum, &total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD), "MPI_Reduce");
    int ok = 1;
    if (rank == 0) {
      const double elements = static_cast<double>(count) * size;
      const double average = total / elements;
      ok = std::fabs(average - expected_sum / elements) <= 1e-6;
      std::cout << "Ranks: " << size << ", average: " << average << '\n';
      std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
    }
    check(MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD), "MPI_Bcast");
    check(MPI_Finalize(), "MPI_Finalize");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
  } catch (const std::bad_alloc&) {
    std::cerr << "Rank " << rank << " host allocation failed\n";
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    return EXIT_FAILURE;
  }
}
