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
#include "device_query_drv.h"
#include <cuda.h>
#include <cstdio>
#include <iostream>
#include <vector>

namespace {
bool check(CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) return true;
  const char* message = nullptr;
  if (cuGetErrorString(status, &message) == CUDA_SUCCESS && message) {
    std::cerr << operation << " failed: " << message << '\n';
  } else {
    std::cerr << operation << " failed with CUDA Driver API error " << status << '\n';
  }
  return false;
}

bool attribute(int* value, CUdevice_attribute key, CUdevice device, const char* name) {
  return check(cuDeviceGetAttribute(value, key, device), name);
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

namespace device_query_drv {
bool run_demo() {
  if (!check(cuInit(0), "cuInit")) return false;
  int count = 0, driver = 0;
  if (!check(cuDeviceGetCount(&count), "cuDeviceGetCount") ||
      !check(cuDriverGetVersion(&driver), "cuDriverGetVersion")) return false;
  if (count <= 0) {
    std::cerr << "No CUDA-capable devices were detected\n";
    return false;
  }

  std::printf("CUDA Device Query (Driver API)\nDetected %d CUDA-capable device(s)\n", count);
  std::vector<CUdevice> devices(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    if (!check(cuDeviceGet(&devices[static_cast<std::size_t>(i)], i), "cuDeviceGet")) return false;
  }
  for (int index = 0; index < count; ++index) {
    const CUdevice device = devices[static_cast<std::size_t>(index)];
    char name[256]{};
    int major = 0, minor = 0, clock = 0, memory_clock = 0, bus_width = 0;
    std::size_t global_memory = 0;
    if (!check(cuDeviceGetName(name, sizeof(name), device), "cuDeviceGetName") ||
        !check(cuDeviceTotalMem(&global_memory, device), "cuDeviceTotalMem") ||
        !attribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device, "compute capability major") ||
        !attribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device, "compute capability minor") ||
        !attribute(&clock, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, device, "clock rate") ||
        !attribute(&memory_clock, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, device, "memory clock rate") ||
        !attribute(&bus_width, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, device, "memory bus width"))
      return false;
    int multiprocessors = 0, l2 = 0, texture_1d = 0, texture_2d_w = 0, texture_2d_h = 0;
    int texture_3d_w = 0, texture_3d_h = 0, texture_3d_d = 0;
    int layered_1d_w = 0, layered_1d_count = 0, layered_2d_w = 0, layered_2d_h = 0, layered_2d_count = 0;
    int constant_memory = 0, shared_block = 0, registers = 0, warp = 0, threads_mp = 0, threads_block = 0;
    int block_x = 0, block_y = 0, block_z = 0, grid_x = 0, grid_y = 0, grid_z = 0, texture_align = 0;
    int max_pitch = 0, overlap = 0, engines = 0, timeout = 0, integrated = 0, host_map = 0;
    int concurrent_kernels = 0, surface_align = 0, ecc = 0, unified = 0, managed = 0;
    int preemption = 0, cooperative = 0, pci_domain = 0, pci_bus = 0, pci_device = 0, mode = 0;
#define DEVICE_QUERY_DRV_ATTR(variable, key) \
    if (!attribute(&(variable), key, device, #key)) return false
    DEVICE_QUERY_DRV_ATTR(multiprocessors, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
    DEVICE_QUERY_DRV_ATTR(l2, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE);
    DEVICE_QUERY_DRV_ATTR(texture_1d, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_WIDTH);
    DEVICE_QUERY_DRV_ATTR(texture_2d_w, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_WIDTH);
    DEVICE_QUERY_DRV_ATTR(texture_2d_h, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_HEIGHT);
    DEVICE_QUERY_DRV_ATTR(texture_3d_w, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH);
    DEVICE_QUERY_DRV_ATTR(texture_3d_h, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_HEIGHT);
    DEVICE_QUERY_DRV_ATTR(texture_3d_d, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH);
    DEVICE_QUERY_DRV_ATTR(layered_1d_w, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_WIDTH);
    DEVICE_QUERY_DRV_ATTR(layered_1d_count, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_LAYERS);
    DEVICE_QUERY_DRV_ATTR(layered_2d_w, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_WIDTH);
    DEVICE_QUERY_DRV_ATTR(layered_2d_h, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_HEIGHT);
    DEVICE_QUERY_DRV_ATTR(layered_2d_count, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_LAYERS);
    DEVICE_QUERY_DRV_ATTR(constant_memory, CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY);
    DEVICE_QUERY_DRV_ATTR(shared_block, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK);
    DEVICE_QUERY_DRV_ATTR(registers, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK);
    DEVICE_QUERY_DRV_ATTR(warp, CU_DEVICE_ATTRIBUTE_WARP_SIZE);
    DEVICE_QUERY_DRV_ATTR(threads_mp, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR);
    DEVICE_QUERY_DRV_ATTR(threads_block, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK);
    DEVICE_QUERY_DRV_ATTR(block_x, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X);
    DEVICE_QUERY_DRV_ATTR(block_y, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y);
    DEVICE_QUERY_DRV_ATTR(block_z, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z);
    DEVICE_QUERY_DRV_ATTR(grid_x, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X);
    DEVICE_QUERY_DRV_ATTR(grid_y, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y);
    DEVICE_QUERY_DRV_ATTR(grid_z, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z);
    DEVICE_QUERY_DRV_ATTR(texture_align, CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT);
    DEVICE_QUERY_DRV_ATTR(max_pitch, CU_DEVICE_ATTRIBUTE_MAX_PITCH);
    DEVICE_QUERY_DRV_ATTR(overlap, CU_DEVICE_ATTRIBUTE_GPU_OVERLAP);
    DEVICE_QUERY_DRV_ATTR(engines, CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT);
    DEVICE_QUERY_DRV_ATTR(timeout, CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT);
    DEVICE_QUERY_DRV_ATTR(integrated, CU_DEVICE_ATTRIBUTE_INTEGRATED);
    DEVICE_QUERY_DRV_ATTR(host_map, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY);
    DEVICE_QUERY_DRV_ATTR(concurrent_kernels, CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS);
    DEVICE_QUERY_DRV_ATTR(surface_align, CU_DEVICE_ATTRIBUTE_SURFACE_ALIGNMENT);
    DEVICE_QUERY_DRV_ATTR(ecc, CU_DEVICE_ATTRIBUTE_ECC_ENABLED);
    DEVICE_QUERY_DRV_ATTR(unified, CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING);
    DEVICE_QUERY_DRV_ATTR(managed, CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY);
    DEVICE_QUERY_DRV_ATTR(preemption, CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED);
    DEVICE_QUERY_DRV_ATTR(cooperative, CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH);
#if CUDA_VERSION < 13000
    int cooperative_multi = 0;
    DEVICE_QUERY_DRV_ATTR(cooperative_multi, CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH);
#endif
    DEVICE_QUERY_DRV_ATTR(pci_domain, CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID);
    DEVICE_QUERY_DRV_ATTR(pci_bus, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID);
    DEVICE_QUERY_DRV_ATTR(pci_device, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID);
    DEVICE_QUERY_DRV_ATTR(mode, CU_DEVICE_ATTRIBUTE_COMPUTE_MODE);
#undef DEVICE_QUERY_DRV_ATTR

    std::printf("\nDevice %d: \"%s\"\n", index, name);
    std::printf("  CUDA Driver Version:                           %d.%d\n", driver / 1000, (driver % 100) / 10);
    std::printf("  CUDA Capability Major/Minor version number:    %d.%d\n", major, minor);
    std::printf("  Total amount of global memory:                 %.0f MBytes (%llu bytes)\n",
                static_cast<double>(global_memory) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(global_memory));
    const int cores = cores_per_multiprocessor(major, minor);
    if (cores) std::printf("  Multiprocessors / CUDA cores:                   %d / %d\n", multiprocessors, cores * multiprocessors);
    else std::printf("  Multiprocessors:                                %d\n", multiprocessors);
    std::printf("  GPU Max Clock rate:                             %.0f MHz (%.2f GHz)\n", clock * 1.0e-3, clock * 1.0e-6);
    std::printf("  Memory Clock rate / Bus Width:                  %.0f MHz / %d-bit\n", memory_clock * 1.0e-3, bus_width);
    if (l2) std::printf("  L2 Cache Size:                                  %d bytes\n", l2);
    std::printf("  Maximum Texture Dimensions:\n"
                "    1D=%d; 2D=%d x %d; 3D=%d x %d x %d\n"
                "    Layered 1D=%d (%d layers); 2D=%d x %d (%d layers)\n",
                texture_1d, texture_2d_w, texture_2d_h, texture_3d_w, texture_3d_h, texture_3d_d,
                layered_1d_w, layered_1d_count, layered_2d_w, layered_2d_h, layered_2d_count);
    std::printf("  Constant / shared memory per block:             %d / %d bytes\n", constant_memory, shared_block);
    std::printf("  Registers per block / Warp size:                %d / %d\n", registers, warp);
    std::printf("  Max threads per multiprocessor / block:          %d / %d\n", threads_mp, threads_block);
    std::printf("  Max block dimensions:                           (%d, %d, %d)\n", block_x, block_y, block_z);
    std::printf("  Max grid dimensions:                            (%d, %d, %d)\n", grid_x, grid_y, grid_z);
    std::printf("  Maximum memory pitch / Texture alignment:       %d / %d bytes\n", max_pitch, texture_align);
    std::printf("  Concurrent copy and kernel execution:            %s (%d copy engine(s))\n",
                overlap ? "Yes" : "No", engines);
    std::printf("  Compute mode:                                    %s\n", compute_mode(mode));
    print_yes_no("Kernel execution timeout:", timeout != 0);
    print_yes_no("Integrated GPU:", integrated != 0);
    print_yes_no("Host memory mapping:", host_map != 0);
    print_yes_no("Concurrent kernel execution:", concurrent_kernels != 0);
    print_yes_no("Surface alignment requirement:", surface_align != 0);
    print_yes_no("ECC:", ecc != 0);
    print_yes_no("Unified virtual addressing:", unified != 0);
    print_yes_no("Managed memory:", managed != 0);
    print_yes_no("Compute preemption:", preemption != 0);
    print_yes_no("Cooperative kernel launch:", cooperative != 0);
#if CUDA_VERSION < 13000
    print_yes_no("Multi-device cooperative kernel launch:", cooperative_multi != 0);
#endif
    std::printf("  PCI Domain / Bus / Device:                      %d / %d / %d\n",
                pci_domain, pci_bus, pci_device);
  }

  if (count > 1) {
    for (int from = 0; from < count; ++from) {
      for (int to = 0; to < count; ++to) {
        if (from == to) continue;
        int accessible = 0;
        if (!check(cuDeviceCanAccessPeer(&accessible, devices[from], devices[to]),
                   "cuDeviceCanAccessPeer")) return false;
        if (accessible) {
          char from_name[256]{}, to_name[256]{};
          if (!check(cuDeviceGetName(from_name, sizeof(from_name), devices[from]), "cuDeviceGetName(from)") ||
              !check(cuDeviceGetName(to_name, sizeof(to_name), devices[to]), "cuDeviceGetName(to)")) return false;
          std::printf("> Peer-to-Peer access from %s (GPU%d) -> %s (GPU%d): Yes\n",
                      from_name, from, to_name, to);
        }
      }
    }
  }
  return true;
}
}  // namespace device_query_drv
