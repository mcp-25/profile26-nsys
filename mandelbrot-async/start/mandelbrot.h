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
#ifndef MANDELBROT_H
#define MANDELBROT_H

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

inline void cuda_check(cudaError_t status) {
	if (status != cudaSuccess) {
		std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
		std::abort();
	}
}

void launch_mandelbrot(unsigned char *image, int first_row, int end_row,
											 cudaStream_t stream = nullptr);

#endif

