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
#include "EGLStream_CUDA_CrossGPU.h"
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#if __has_include(<EGL/egl.h>)
#include <EGL/egl.h>
#endif
namespace EGLStream_CUDA_CrossGPU {
int run_demo(bool cross_device) {
#if !__has_include(<EGL/egl.h>)
  std::puts("SKIP: EGL/EGLStream dependencies are unavailable (exit 77)");
  return 77;
#else
  auto has_extension = [](const char* extensions, const char* name) {
    if (!extensions) return false;
    const std::size_t length = std::strlen(name);
    for (const char* current = extensions; (current = std::strstr(current, name)); ++current) {
      if ((current == extensions || current[-1] == ' ') &&
          (current[length] == '\0' || current[length] == ' ')) return true;
    }
    return false;
  };
  EGLDisplay display=eglGetDisplay(EGL_DEFAULT_DISPLAY);
  if(display==EGL_NO_DISPLAY||eglInitialize(display,nullptr,nullptr)!=EGL_TRUE){
    std::puts("SKIP: no usable EGL display (exit 77)");
    return 77;
  }
  int devices=0;
  const cudaError_t device_status=cudaGetDeviceCount(&devices);
  if(device_status==cudaErrorNoDevice||(device_status==cudaSuccess&&devices==0)){
    eglTerminate(display);
    std::puts("SKIP: no CUDA device (exit 77)");
    return 77;
  }
  if(device_status!=cudaSuccess){
    std::fprintf(stderr,"cudaGetDeviceCount failed: %s\n",cudaGetErrorString(device_status));
    eglTerminate(display);
    return 1;
  }
  if(cross_device && devices<2){eglTerminate(display);std::puts("SKIP: cross-device mode requires two CUDA devices (exit 77)");return 77;}
  if(!has_extension(eglQueryString(display,EGL_EXTENSIONS),"EGL_KHR_stream")){
    eglTerminate(display);
    std::puts("SKIP: active EGL implementation does not support EGL_KHR_stream (exit 77)");
    return 77;
  }
  eglTerminate(display);
  std::puts("SKIP: CUDA/EGLStream cross-device frame exchange is not implemented in this build (exit 77)");
  return 77;
#endif
}
}
