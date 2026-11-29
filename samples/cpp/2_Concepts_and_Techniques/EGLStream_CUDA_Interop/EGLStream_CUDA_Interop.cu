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
 * PURPOSE ARE DISCLAIMED.
 */
#include "EGLStream_CUDA_Interop.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <cudaEGL.h>
#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <vector>

namespace EGLStream_CUDA_Interop {
namespace {
constexpr unsigned int kWidth = 64;
constexpr unsigned int kHeight = 32;

struct EglCudaApi {
  decltype(&cuEGLStreamConsumerConnect) consumer_connect = nullptr;
  decltype(&cuEGLStreamProducerConnect) producer_connect = nullptr;
  decltype(&cuEGLStreamProducerPresentFrame) producer_present = nullptr;
  decltype(&cuEGLStreamConsumerAcquireFrame) consumer_acquire = nullptr;
  decltype(&cuGraphicsResourceGetMappedEglFrame) get_mapped_frame = nullptr;
  decltype(&cuEGLStreamConsumerReleaseFrame) consumer_release = nullptr;
  decltype(&cuEGLStreamProducerReturnFrame) producer_return = nullptr;
  decltype(&cuEGLStreamProducerDisconnect) producer_disconnect = nullptr;
  decltype(&cuEGLStreamConsumerDisconnect) consumer_disconnect = nullptr;
};

template <typename Function>
bool load_symbol(void* library, Function* function, const char* name) {
  *function = reinterpret_cast<Function>(dlsym(library, name));
  if (*function) return true;
  std::fprintf(stderr, "CUDA driver does not provide %s\n", name);
  return false;
}

bool has_extension(const char* extensions, const char* name) {
  if (!extensions) return false;
  const std::size_t length = std::strlen(name);
  for (const char* current = extensions; (current = std::strstr(current, name)); ++current) {
    if ((current == extensions || current[-1] == ' ') &&
        (current[length] == '\0' || current[length] == ' ')) return true;
  }
  return false;
}

bool check_cuda(CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) return true;
  const char* message = nullptr;
  cuGetErrorString(status, &message);
  std::fprintf(stderr, "%s failed: %s (%d)\n", operation,
               message ? message : "unknown CUDA driver error", status);
  return false;
}

bool check_egl(EGLBoolean status, const char* operation) {
  if (status == EGL_TRUE) return true;
  std::fprintf(stderr, "%s failed with EGL error 0x%x\n", operation,
               eglGetError());
  return false;
}
}  // namespace

int run_demo() {
  EGLDisplay display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
  if (display == EGL_NO_DISPLAY || eglInitialize(display, nullptr, nullptr) != EGL_TRUE) {
    std::puts("SKIP: no usable EGL display (exit 77)");
    return 77;
  }

  const char* extensions = eglQueryString(display, EGL_EXTENSIONS);
  if (!has_extension(extensions, "EGL_KHR_stream")) {
    eglTerminate(display);
    std::puts("SKIP: active EGL implementation does not support EGL_KHR_stream (exit 77)");
    return 77;
  }

  auto create_stream = reinterpret_cast<PFNEGLCREATESTREAMKHRPROC>(
      eglGetProcAddress("eglCreateStreamKHR"));
  auto destroy_stream = reinterpret_cast<PFNEGLDESTROYSTREAMKHRPROC>(
      eglGetProcAddress("eglDestroyStreamKHR"));
  if (!create_stream || !destroy_stream) {
    eglTerminate(display);
    std::puts("SKIP: EGL_KHR_stream entry points are unavailable (exit 77)");
    return 77;
  }

  void* driver_library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!driver_library) {
    std::puts("SKIP: CUDA driver library is unavailable (exit 77)");
    eglTerminate(display);
    return 77;
  }
  EglCudaApi egl_cuda;
  if (!load_symbol(driver_library, &egl_cuda.consumer_connect, "cuEGLStreamConsumerConnect") ||
      !load_symbol(driver_library, &egl_cuda.producer_connect, "cuEGLStreamProducerConnect") ||
      !load_symbol(driver_library, &egl_cuda.producer_present, "cuEGLStreamProducerPresentFrame") ||
      !load_symbol(driver_library, &egl_cuda.consumer_acquire, "cuEGLStreamConsumerAcquireFrame") ||
      !load_symbol(driver_library, &egl_cuda.get_mapped_frame, "cuGraphicsResourceGetMappedEglFrame") ||
      !load_symbol(driver_library, &egl_cuda.consumer_release, "cuEGLStreamConsumerReleaseFrame") ||
      !load_symbol(driver_library, &egl_cuda.producer_return, "cuEGLStreamProducerReturnFrame") ||
      !load_symbol(driver_library, &egl_cuda.producer_disconnect, "cuEGLStreamProducerDisconnect") ||
      !load_symbol(driver_library, &egl_cuda.consumer_disconnect, "cuEGLStreamConsumerDisconnect")) {
    dlclose(driver_library);
    eglTerminate(display);
    std::puts("SKIP: CUDA driver does not support EGLStream interop (exit 77)");
    return 77;
  }

  CUresult status = cuInit(0);
  if (status != CUDA_SUCCESS) {
    check_cuda(status, "cuInit");
    dlclose(driver_library);
    eglTerminate(display);
    return status == CUDA_ERROR_NO_DEVICE ? 77 : 1;
  }
  int device_count = 0;
  if (!check_cuda(cuDeviceGetCount(&device_count), "cuDeviceGetCount")) {
    dlclose(driver_library);
    eglTerminate(display);
    return 1;
  }
  if (device_count == 0) {
    dlclose(driver_library);
    eglTerminate(display);
    std::puts("SKIP: no CUDA device (exit 77)");
    return 77;
  }

  CUdevice device = 0;
  CUcontext context = nullptr;
  CUdeviceptr allocation = 0;
  CUeglStreamConnection consumer = nullptr;
  CUeglStreamConnection producer = nullptr;
  EGLStreamKHR stream = EGL_NO_STREAM_KHR;
  CUgraphicsResource resource = nullptr;
  bool context_created = false;
  bool consumer_connected = false;
  bool producer_connected = false;
  bool frame_acquired = false;
  bool frame_pending = false;
  int result = 1;

  status = cuDeviceGet(&device, 0);
  if (!check_cuda(status, "cuDeviceGet") ||
      !check_cuda(cuCtxCreate(&context, nullptr, 0, device), "cuCtxCreate")) {
    goto cleanup;
  }
  context_created = true;

  {
    const EGLint stream_attributes[] = {EGL_NONE};
    stream = create_stream(display, stream_attributes);
  }
  if (stream == EGL_NO_STREAM_KHR) {
    std::fprintf(stderr, "eglCreateStreamKHR failed with EGL error 0x%x\n", eglGetError());
    goto cleanup;
  }

  status = egl_cuda.consumer_connect(&consumer, stream);
  if (status == CUDA_ERROR_NOT_SUPPORTED) {
    std::puts("SKIP: CUDA driver does not support EGLStream consumer interop (exit 77)");
    result = 77;
    goto cleanup;
  }
  if (!check_cuda(status, "cuEGLStreamConsumerConnect")) goto cleanup;
  consumer_connected = true;
  status = egl_cuda.producer_connect(&producer, stream, kWidth, kHeight);
  if (status == CUDA_ERROR_NOT_SUPPORTED) {
    std::puts("SKIP: CUDA driver does not support EGLStream producer interop (exit 77)");
    result = 77;
    goto cleanup;
  }
  if (!check_cuda(status, "cuEGLStreamProducerConnect")) goto cleanup;
  producer_connected = true;

  {
    const std::size_t pitch = kWidth * 4;
    const std::size_t frame_bytes = pitch * kHeight;
    std::vector<unsigned char> expected(frame_bytes);
    std::vector<unsigned char> actual(frame_bytes);
    for (unsigned int y = 0; y < kHeight; ++y) {
      for (unsigned int x = 0; x < kWidth; ++x) {
        const std::size_t i = (static_cast<std::size_t>(y) * kWidth + x) * 4;
        expected[i + 0] = static_cast<unsigned char>(x);
        expected[i + 1] = static_cast<unsigned char>(y);
        expected[i + 2] = static_cast<unsigned char>(x ^ y);
        expected[i + 3] = 255;
      }
    }

    if (!check_cuda(cuMemAlloc(&allocation, frame_bytes), "cuMemAlloc(frame)") ||
        !check_cuda(cuMemcpyHtoD(allocation, expected.data(), frame_bytes),
                    "cuMemcpyHtoD(frame)")) goto cleanup;

    CUeglFrame frame{};
    frame.frame.pPitch[0] = reinterpret_cast<void*>(static_cast<std::uintptr_t>(allocation));
    frame.width = kWidth;
    frame.height = kHeight;
    frame.depth = 1;
    frame.pitch = static_cast<unsigned int>(pitch);
    frame.planeCount = 1;
    frame.numChannels = 4;
    frame.frameType = CU_EGL_FRAME_TYPE_PITCH;
    frame.eglColorFormat = CU_EGL_COLOR_FORMAT_RGBA;
    frame.cuFormat = CU_AD_FORMAT_UNSIGNED_INT8;

    CUstream cuda_stream = nullptr;
    if (!check_cuda(egl_cuda.producer_present(&producer, frame, &cuda_stream),
                    "cuEGLStreamProducerPresentFrame")) goto cleanup;
    frame_pending = true;
    if (!check_cuda(egl_cuda.consumer_acquire(
                        &consumer, &resource, &cuda_stream, 5000000),
                    "cuEGLStreamConsumerAcquireFrame")) goto cleanup;
    frame_acquired = true;

    CUeglFrame received{};
    if (!check_cuda(egl_cuda.get_mapped_frame(&received, resource, 0, 0),
                    "cuGraphicsResourceGetMappedEglFrame") ||
        received.frameType != CU_EGL_FRAME_TYPE_PITCH ||
        received.width != kWidth || received.height != kHeight ||
        received.pitch < pitch || received.frame.pPitch[0] == nullptr) {
      std::fprintf(stderr, "Received EGL frame has unexpected format or dimensions\n");
      goto cleanup;
    }

    const CUdeviceptr received_pointer =
        static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(received.frame.pPitch[0]));
    for (unsigned int y = 0; y < kHeight; ++y) {
      if (!check_cuda(cuMemcpyDtoH(actual.data() + static_cast<std::size_t>(y) * pitch,
                                   received_pointer + static_cast<std::size_t>(y) * received.pitch,
                                   pitch),
                      "cuMemcpyDtoH(frame row)")) goto cleanup;
    }
    if (actual != expected) {
      std::fprintf(stderr, "CUDA/EGLStream frame content did not match the producer input\n");
      goto cleanup;
    }

    if (!check_cuda(egl_cuda.consumer_release(
                        &consumer, resource, &cuda_stream),
                    "cuEGLStreamConsumerReleaseFrame")) goto cleanup;
    frame_acquired = false;
    resource = nullptr;

    CUeglFrame returned{};
    if (!check_cuda(egl_cuda.producer_return(&producer, &returned, &cuda_stream),
                    "cuEGLStreamProducerReturnFrame")) goto cleanup;
    frame_pending = false;
  }
  result = 0;

cleanup:
  if (frame_acquired) {
    const CUresult release_status = egl_cuda.consumer_release(&consumer, resource, nullptr);
    if (release_status != CUDA_SUCCESS) check_cuda(release_status, "cuEGLStreamConsumerReleaseFrame");
    else frame_acquired = false;
  }
  if (frame_pending && producer_connected) {
    CUeglFrame returned{};
    const CUresult return_status = egl_cuda.producer_return(&producer, &returned, nullptr);
    if (return_status != CUDA_SUCCESS) {
      check_cuda(return_status, "cuEGLStreamProducerReturnFrame");
      result = 1;
    }
  }
  if (producer_connected) {
    const CUresult disconnect_status = egl_cuda.producer_disconnect(&producer);
    if (disconnect_status != CUDA_SUCCESS) {
      check_cuda(disconnect_status, "cuEGLStreamProducerDisconnect");
      result = 1;
    }
  }
  if (consumer_connected) {
    const CUresult disconnect_status = egl_cuda.consumer_disconnect(&consumer);
    if (disconnect_status != CUDA_SUCCESS) {
      check_cuda(disconnect_status, "cuEGLStreamConsumerDisconnect");
      result = 1;
    }
  }
  if (stream != EGL_NO_STREAM_KHR && !check_egl(destroy_stream(display, stream),
                                                "eglDestroyStreamKHR")) result = 1;
  if (allocation && !check_cuda(cuMemFree(allocation), "cuMemFree(frame)")) result = 1;
  if (context_created && !check_cuda(cuCtxDestroy(context), "cuCtxDestroy")) result = 1;
  dlclose(driver_library);
  if (!check_egl(eglTerminate(display), "eglTerminate")) result = 1;
  if (result == 0) std::puts("EGLStream_CUDA_Interop PASSED: CUDA frame round-trip verified");
  return result;
}
}  // namespace EGLStream_CUDA_Interop
