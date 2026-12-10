/*
 *  Copyright 2014 NVIDIA Corporation
 *  
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *  
 *      http://www.apache.org/licenses/LICENSE-2.0
 *  
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 */

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include "mandelbrot.h"
#include "constants.h"

using namespace std;

__device__ unsigned char mandelbrot(int Px, int Py) {
  double x0=xmin+Px*dx;
  double y0=ymin+Py*dy;
  double x=0.0;
  double y=0.0;
  int i;
  for(i=0;x*x+y*y<4.0 && i<MAX_ITERS;i++) {
    double xtemp=x*x-y*y+x0;
    y=2*x*y+y0;
    x=xtemp;
  }
  return (double)MAX_COLOR*i/MAX_ITERS;
}

__global__ void mandelbrot_kernel(unsigned char *image, int first_row, int end_row) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = first_row + blockIdx.y * blockDim.y + threadIdx.y;
  if (col < WIDTH && row < end_row) {
    image[static_cast<size_t>(row) * WIDTH + col] = mandelbrot(col, row);
  }
}

void launch_mandelbrot(unsigned char *image, int first_row, int end_row,
                       cudaStream_t stream) {
  dim3 threads(32, 8);
  dim3 grid((WIDTH + threads.x - 1) / threads.x,
            (end_row - first_row + threads.y - 1) / threads.y);
  mandelbrot_kernel<<<grid, threads, 0, stream>>>(image, first_row, end_row);
  cuda_check(cudaGetLastError());
}
