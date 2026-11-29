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
#include "device_query.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

namespace {
bool check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}

bool attribute(int* value, cudaDeviceAttr key, int device, const char* name) {
  return check(cudaDeviceGetAttribute(value, key, device), name);
}

int cores_per_multiprocessor(int major, int minor) {
  switch (major) {
    case 2: return minor == 0 ? 32 : 48;
    case 3: return 192;
    case 5: return 128;
    case 6: return minor == 0 ? 64 : 128;
    case 7: return 64;
    case 8: return minor == 0 ? 64 : 128;
    case 9:
    case 10:
    case 11:
    case 12: return 128;
    default: return 0;
  }
}

const char* compute_mode(int mode) {
  static const char* const names[] = {
      "Default", "Exclusive", "Prohibited", "Exclusive Process"};
  return mode >= 0 && mode < 4 ? names[mode] : "Unknown";
}

void print_yes_no(const char* label, bool value) {
  std::printf("  %-48s%s\n", label, value ? "Yes" : "No");
}
}  // namespace

namespace device_query {
bool run_demo() {
  int count = 0, driver = 0, runtime = 0;
  if (!check(cudaGetDeviceCount(&count), "cudaGetDeviceCount") ||
      !check(cudaDriverGetVersion(&driver), "cudaDriverGetVersion") ||
      !check(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion")) return false;
  if (count <= 0) {
    std::cerr << "No CUDA-capable devices were detected\n";
    return false;
  }

  std::printf("CUDA Device Query (Runtime API)\nDetected %d CUDA-capable device(s)\n", count);
  std::vector<cudaDeviceProp> properties(static_cast<std::size_t>(count));
  for (int device = 0; device < count; ++device) {
    cudaDeviceProp& prop = properties[static_cast<std::size_t>(device)];
    if (!check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties")) return false;

    int clock = 0, memory_clock = 0, overlap = 0, timeout = 0, mode = 0;
    if (!attribute(&clock, cudaDevAttrClockRate, device, "cudaDevAttrClockRate") ||
        !attribute(&memory_clock, cudaDevAttrMemoryClockRate, device, "cudaDevAttrMemoryClockRate") ||
        !attribute(&overlap, cudaDevAttrGpuOverlap, device, "cudaDevAttrGpuOverlap") ||
        !attribute(&timeout, cudaDevAttrKernelExecTimeout, device, "cudaDevAttrKernelExecTimeout") ||
        !attribute(&mode, cudaDevAttrComputeMode, device, "cudaDevAttrComputeMode")) return false;

    std::printf("\nDevice %d: \"%s\"\n", device, prop.name);
    std::printf("  CUDA Driver Version / Runtime Version          %d.%d / %d.%d\n",
                driver / 1000, (driver % 100) / 10, runtime / 1000, (runtime % 100) / 10);
    std::printf("  CUDA Capability Major/Minor version number:    %d.%d\n", prop.major, prop.minor);
    std::printf("  Total amount of global memory:                 %.0f MBytes (%llu bytes)\n",
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(prop.totalGlobalMem));
    const int cores = cores_per_multiprocessor(prop.major, prop.minor);
    if (cores) {
      std::printf("  Multiprocessors / CUDA cores:                   %d / %d\n",
                  prop.multiProcessorCount, cores * prop.multiProcessorCount);
    } else {
      std::printf("  Multiprocessors:                                %d\n", prop.multiProcessorCount);
    }
    std::printf("  GPU Max Clock rate:                             %.0f MHz (%.2f GHz)\n",
                clock * 1.0e-3, clock * 1.0e-6);
    std::printf("  Memory Clock rate / Bus Width:                  %.0f MHz / %d-bit\n",
                memory_clock * 1.0e-3, prop.memoryBusWidth);
    if (prop.l2CacheSize) std::printf("  L2 Cache Size:                                  %d bytes\n", prop.l2CacheSize);
    std::printf("  Maximum Texture Dimensions:\n"
                "    1D=%d; 2D=%d x %d; 3D=%d x %d x %d\n"
                "    Layered 1D=%d (%d layers); 2D=%d x %d (%d layers)\n",
                prop.maxTexture1D, prop.maxTexture2D[0], prop.maxTexture2D[1],
                prop.maxTexture3D[0], prop.maxTexture3D[1], prop.maxTexture3D[2],
                prop.maxTexture1DLayered[0], prop.maxTexture1DLayered[1],
                prop.maxTexture2DLayered[0], prop.maxTexture2DLayered[1],
                prop.maxTexture2DLayered[2]);
    std::printf("  Constant / shared memory per block:             %zu / %zu bytes\n",
                prop.totalConstMem, prop.sharedMemPerBlock);
    std::printf("  Shared memory per multiprocessor:               %zu bytes\n",
                prop.sharedMemPerMultiprocessor);
    std::printf("  Registers per block / Warp size:                %d / %d\n",
                prop.regsPerBlock, prop.warpSize);
    std::printf("  Max threads per multiprocessor / block:          %d / %d\n",
                prop.maxThreadsPerMultiProcessor, prop.maxThreadsPerBlock);
    std::printf("  Max block dimensions:                           (%d, %d, %d)\n",
                prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
    std::printf("  Max grid dimensions:                            (%d, %d, %d)\n",
                prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
    std::printf("  Maximum memory pitch / Texture alignment:       %zu / %zu bytes\n",
                prop.memPitch, prop.textureAlignment);
    std::printf("  Concurrent copy and kernel execution:            %s (%d copy engine(s))\n",
                overlap ? "Yes" : "No", prop.asyncEngineCount);
    std::printf("  Compute mode:                                    %s\n", compute_mode(mode));
    print_yes_no("Kernel execution timeout:", timeout != 0);
    print_yes_no("Integrated GPU:", prop.integrated != 0);
    print_yes_no("Host memory mapping:", prop.canMapHostMemory != 0);
    print_yes_no("Surface alignment requirement:", prop.surfaceAlignment != 0);
    print_yes_no("ECC:", prop.ECCEnabled != 0);
    print_yes_no("Unified virtual addressing:", prop.unifiedAddressing != 0);
    print_yes_no("Managed memory:", prop.managedMemory != 0);
    print_yes_no("Compute preemption:", prop.computePreemptionSupported != 0);
    print_yes_no("Cooperative kernel launch:", prop.cooperativeLaunch != 0);
#if CUDART_VERSION < 13000
    print_yes_no("Multi-device cooperative kernel launch:",
                 prop.cooperativeMultiDeviceLaunch != 0);
#endif
    std::printf("  PCI Domain / Bus / Device:                      %d / %d / %d\n",
                prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
  }

  if (count > 1) {
    for (int from = 0; from < count; ++from) {
      for (int to = 0; to < count; ++to) {
        if (from == to) continue;
        int accessible = 0;
        if (!check(cudaDeviceCanAccessPeer(&accessible, from, to), "cudaDeviceCanAccessPeer"))
          return false;
        std::printf("> Peer access from %s (GPU%d) -> %s (GPU%d): %s\n",
                    properties[from].name, from, properties[to].name, to,
                    accessible ? "Yes" : "No");
      }
    }
  }
  std::printf("\nDevice summary, CUDA Driver = %d.%d, CUDA Runtime = %d.%d, NumDevs = %d\n",
              driver / 1000, (driver % 100) / 10, runtime / 1000, (runtime % 100) / 10, count);
  return true;
}
}  // namespace device_query
