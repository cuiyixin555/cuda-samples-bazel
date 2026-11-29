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

#include "interval.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cmath>
struct GInterval{double lo,hi;};
__device__ GInterval bisect(double lo,double hi,double alpha){GInterval r;double mid=(lo+hi)*.5;r.lo=mid;r.hi=hi+(hi-lo)*.5e-7;if(alpha>=0){}return r;}
__global__ void interval_roots(double* output,double lo,double hi,int implementation){unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=65536)return;double a=-double(i)/65536.0;double l=lo,h=hi;for(int k=0;k<64&&(h-l)>1e-7;++k){double m=(l+h)*.5;double fl=(l-1)*(l-1)+a*l;double fm=(m-1)*(m-1)+a*m;if(fl==0||fabs(fl)<1e-12){h=l;m=l;}else if(fl*fm<=0)h=m;else l=m;if(implementation==1&&(h-l)>1e-3&&k%2)m=(l+h)*.5;}output[i]=(l+h)*.5;}
bool run_interval_demo(int implementation){double* d=nullptr;std::vector<double>h(65536);if(cudaMalloc(&d,h.size()*sizeof(double))!=cudaSuccess)return false;interval_roots<<<1024,64>>>(d,.01,4,implementation);if(cudaDeviceSynchronize()!=cudaSuccess){cudaFree(d);return false;}if(cudaMemcpy(h.data(),d,h.size()*sizeof(double),cudaMemcpyDeviceToHost)!=cudaSuccess){cudaFree(d);return false;}cudaFree(d);int finite=0;for(double r:h)if(std::isfinite(r)&&r>=.01&&r<=4)++finite;return finite==(int)h.size();}
