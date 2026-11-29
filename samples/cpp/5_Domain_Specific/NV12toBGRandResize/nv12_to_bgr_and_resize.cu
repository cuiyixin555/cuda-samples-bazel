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
#include "nv12_to_bgr_and_resize.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace nv12_to_bgr_and_resize {
namespace {
void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }

__global__ void convert_resize(const unsigned char* nv12, unsigned char* planar,
                               int sw, int sh, int dw, int dh) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dw * dh) return;
  int x = i % dw, y = i / dw;
  int sx = x * sw / dw, sy = y * sh / dh;
  int Y = nv12[sy * sw + sx];
  int uv = sw * sh + (sy / 2) * sw + (sx & ~1);
  int U = nv12[uv], V = nv12[uv + 1];
  int c = max(0, Y - 16), d = U - 128, e = V - 128;
  int b = (298 * c + 516 * d + 128) >> 8;
  int g = (298 * c - 100 * d - 208 * e + 128) >> 8;
  int r = (298 * c + 409 * e + 128) >> 8;
  planar[i] = (unsigned char)max(0, min(255, b));
  planar[dw * dh + i] = (unsigned char)max(0, min(255, g));
  planar[2 * dw * dh + i] = (unsigned char)max(0, min(255, r));
}
}

bool run_demo() {
  constexpr int sw=16, sh=12, dw=11, dh=9, pixels=dw*dh;
  std::vector<unsigned char> in(sw*sh*3/2), gpu(3*pixels), cpu(3*pixels);
  for (int y=0;y<sh;++y) for (int x=0;x<sw;++x) in[y*sw+x]=(unsigned char)(48+(x*7+y*11)%190);
  for (int y=0;y<sh/2;++y) for (int x=0;x<sw;x+=2) {
    int p=sw*sh+y*sw+x; in[p]=(unsigned char)(96+(x*3+y*5)%80); in[p+1]=(unsigned char)(112+(x*5+y*7)%80);
  }
  for (int i=0;i<pixels;++i) {
    int x=i%dw,y=i/dw,sx=x*sw/dw,sy=y*sh/dh,Y=in[sy*sw+sx];
    int p=sw*sh+(sy/2)*sw+(sx&~1),c=std::max(0,Y-16),d=(int)in[p]-128,e=(int)in[p+1]-128;
    int v[3]={(298*c+516*d+128)>>8,(298*c-100*d-208*e+128)>>8,(298*c+409*e+128)>>8};
    for(int q=0;q<3;++q) cpu[q*pixels+i]=(unsigned char)std::clamp(v[q],0,255);
  }
  unsigned char *di=nullptr,*doo=nullptr;
  check(cudaMalloc((void**)&di,in.size())); check(cudaMalloc((void**)&doo,gpu.size()));
  check(cudaMemcpy(di,in.data(),in.size(),cudaMemcpyHostToDevice));
  convert_resize<<<(pixels+127)/128,128>>>(di,doo,sw,sh,dw,dh);
  check(cudaGetLastError()); check(cudaMemcpy(gpu.data(),doo,gpu.size(),cudaMemcpyDeviceToHost));
  check(cudaFree(doo)); check(cudaFree(di));
  bool ok=gpu==cpu; std::printf("NV12toBGRandResize: nearest resize + NV12 to planar BGR %s\n",ok?"validated":"mismatch");
  return ok;
}
}
