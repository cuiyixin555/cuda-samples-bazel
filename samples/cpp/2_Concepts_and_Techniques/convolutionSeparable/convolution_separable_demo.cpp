// MIT License
//
// Copyright (c) 2025 CUI Xin (崔 欣)
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "convolution_separable.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

int main(){
  const int w=512,h=512;float kernel[KERNEL_LENGTH];
  for(int i=0;i<KERNEL_LENGTH;++i)kernel[i]=(i%7)+1.0f;
  std::vector<float> src(w*h),buf(w*h),gpu(w*h),cpu(w*h);
  srand(200);for(float &v:src)v=(float)(rand()%16);
  float *dsrc,*dbuf,*dgpu;cudaMalloc(&dsrc,src.size()*sizeof(float));cudaMalloc(&dbuf,buf.size()*sizeof(float));cudaMalloc(&dgpu,gpu.size()*sizeof(float));
  cudaMemcpy(dsrc,src.data(),src.size()*sizeof(float),cudaMemcpyHostToDevice);setConvolutionKernel(kernel);
  convolutionRowsGPU(dbuf,dsrc,w,h);convolutionColumnsGPU(dgpu,dbuf,w,h);cudaDeviceSynchronize();
  cudaMemcpy(gpu.data(),dgpu,gpu.size()*sizeof(float),cudaMemcpyDeviceToHost);
  convolutionRowCPU(buf.data(),src.data(),kernel,w,h,KERNEL_RADIUS);convolutionColumnCPU(cpu.data(),buf.data(),kernel,w,h,KERNEL_RADIUS);
  double delta=0,sum=0;for(size_t i=0;i<cpu.size();++i){double d=gpu[i]-cpu[i];delta+=d*d;sum+=cpu[i]*cpu[i];}
  double rel=std::sqrt(delta/sum);bool ok=rel<1e-5;cudaFree(dgpu);cudaFree(dbuf);cudaFree(dsrc);
  std::printf("convolutionSeparable: relative L2 = %.3e\n",rel);std::cout<<(ok?"Test PASSED":"Test FAILED")<<'\n';return ok?EXIT_SUCCESS:EXIT_FAILURE;
}
