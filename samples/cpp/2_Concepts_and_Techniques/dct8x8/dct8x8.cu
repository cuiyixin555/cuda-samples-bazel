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
#include "dct8x8.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
namespace dct8x8 {
__global__ void dct_kernel(float *dst,const float *src,int w,int h){
  int bx=blockIdx.x,by=blockIdx.y,x=threadIdx.x,y=threadIdx.y;
  int px=bx*8+x,py=by*8+y; if(px>=w||py>=h)return;
  float sum=0.0f;
  for(int py2=0;py2<8;++py2)for(int px2=0;px2<8;++px2){
    int sx=bx*8+px2,sy=by*8+py2;
    if(sx<w&&sy<h)sum+=src[sy*w+sx]*cosf((2*px2+1)*x*3.141592653589793f/16.0f)*cosf((2*py2+1)*y*3.141592653589793f/16.0f);
  }
  float ax=x==0?sqrtf(1.0f/8.0f):sqrtf(2.0f/8.0f),ay=y==0?sqrtf(1.0f/8.0f):sqrtf(2.0f/8.0f);
  dst[py*w+px]=ax*ay*sum;
}
bool run_demo(){
  const int w=128,h=128,n=w*h;std::vector<float> src(n),gpu(n),cpu(n);
  for(int y=0;y<h;++y)for(int x=0;x<w;++x)src[y*w+x]=(float)(16+((x*3+y*7)%128));
  float *ds,*dg;cudaMalloc(&ds,n*sizeof(float));cudaMalloc(&dg,n*sizeof(float));cudaMemcpy(ds,src.data(),n*sizeof(float),cudaMemcpyHostToDevice);
  dim3 b(8,8),g(w/8,h/8);dct_kernel<<<g,b>>>(dg,ds,w,h);cudaMemcpy(gpu.data(),dg,n*sizeof(float),cudaMemcpyDeviceToHost);cudaDeviceSynchronize();
  for(int by=0;by<h/8;++by)for(int bx=0;bx<w/8;++bx)for(int v=0;v<8;++v)for(int u=0;u<8;++u){
    double sum=0;for(int y=0;y<8;++y)for(int x=0;x<8;++x)sum+=src[(by*8+y)*w+bx*8+x]*cos((2*x+1)*u*M_PI/16)*cos((2*y+1)*v*M_PI/16);
    double cu=u==0?1/sqrt(8.0):sqrt(2.0/8),cv=v==0?1/sqrt(8.0):sqrt(2.0/8);cpu[(by*8+v)*w+bx*8+u]=(float)(cu*cv*sum);
  }
  double delta=0,sum=0;for(int i=0;i<n;++i){double d=gpu[i]-cpu[i];delta+=d*d;sum+=cpu[i]*cpu[i];}double rel=sqrt(delta/sum);
  cudaFree(dg);cudaFree(ds);bool ok=rel<1e-4;std::printf("dct8x8: 128x128 8x8 DCT relative L2 = %.3e\n",rel);return ok;
}
}
