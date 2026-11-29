/* Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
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
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#include "cuda_graphs_perf_scaling.h"

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {
constexpr int kTrials = 5;
constexpr std::array<int, 5> kGraphSizes = {1, 4, 16, 64, 256};

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

template <typename T>
struct DeviceBuffer {
    T *data = nullptr;
    explicit DeviceBuffer(size_t count) { check(cudaMalloc(&data, count * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(data); }
};

struct Stream {
    cudaStream_t value = nullptr;
    Stream() { check(cudaStreamCreate(&value)); }
    ~Stream() {
        if (value) {
            cudaStreamDestroy(value);
        }
    }
};

struct Event {
    cudaEvent_t value = nullptr;
    Event() { check(cudaEventCreate(&value)); }
    ~Event() {
        if (value) {
            cudaEventDestroy(value);
        }
    }
};

__global__ void increment(int *counter) {
    atomicAdd(counter, 1);
}

struct Measurements {
    double captureUs;
    double instantiateUs;
    double launchUs;
};

Measurements runGraph(int nodeCount, int *counter, cudaStream_t stream) {
    cudaGraph_t graph = nullptr;
    const auto captureStart = std::chrono::steady_clock::now();
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < nodeCount; ++i) {
        increment<<<1, 1, 0, stream>>>(counter);
    }
    check(cudaGetLastError());
    check(cudaStreamEndCapture(stream, &graph));
    const auto captureEnd = std::chrono::steady_clock::now();

    cudaGraphExec_t executable = nullptr;
    const auto instantiateStart = std::chrono::steady_clock::now();
    check(cudaGraphInstantiateWithFlags(&executable, graph, 0));
    const auto instantiateEnd = std::chrono::steady_clock::now();

    Event start;
    Event stop;
    double totalLaunchUs = 0.0;
    for (int trial = 0; trial < kTrials; ++trial) {
        check(cudaMemsetAsync(counter, 0, sizeof(int), stream));
        check(cudaEventRecord(start.value, stream));
        check(cudaGraphLaunch(executable, stream));
        check(cudaEventRecord(stop.value, stream));
        check(cudaEventSynchronize(stop.value));
        float elapsedMs = 0.0f;
        check(cudaEventElapsedTime(&elapsedMs, start.value, stop.value));
        totalLaunchUs += static_cast<double>(elapsedMs) * 1000.0;

        int observed = 0;
        check(cudaMemcpy(&observed, counter, sizeof(observed), cudaMemcpyDeviceToHost));
        if (observed != nodeCount) {
            cudaGraphExecDestroy(executable);
            cudaGraphDestroy(graph);
            throw std::runtime_error("graph replay produced an incorrect counter");
        }
    }

    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    return {
        std::chrono::duration<double, std::micro>(captureEnd - captureStart).count(),
        std::chrono::duration<double, std::micro>(instantiateEnd - instantiateStart).count(),
        totalLaunchUs / kTrials,
    };
}
}  // namespace

int runSample() {
    int deviceCount = 0;
    const cudaError_t deviceStatus = cudaGetDeviceCount(&deviceCount);
    if (deviceStatus == cudaErrorNoDevice || deviceStatus == cudaErrorInsufficientDriver ||
        (deviceStatus == cudaSuccess && deviceCount == 0)) {
        std::puts("SKIP: no usable CUDA device");
        return 77;
    }
    try {
        check(deviceStatus);
        DeviceBuffer<int> counter(1);
        Stream stream;
        (void)runGraph(kGraphSizes.front(), counter.data, stream.value);
        std::puts("nodes,capture_us,instantiate_us,replay_us");
        for (int nodes : kGraphSizes) {
            const Measurements measurement = runGraph(nodes, counter.data, stream.value);
            std::printf("%d,%.3f,%.3f,%.3f\n",
                        nodes, measurement.captureUs, measurement.instantiateUs, measurement.launchUs);
        }
        std::puts("cudaGraphsPerfScaling: PASS (all graph replays validated)");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "cudaGraphsPerfScaling: FAIL: %s\n", error.what());
        return 1;
    }
}
