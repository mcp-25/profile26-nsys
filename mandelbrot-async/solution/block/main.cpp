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
#include <cstring>
#include <chrono>
#include "mandelbrot.h"
#include "constants.h"

using namespace std;

int main() {
  constexpr int num_blocks = 8;
  const size_t pixel_count = static_cast<size_t>(WIDTH) * HEIGHT;
  unsigned char *image, *device_image;
  cuda_check(cudaMallocHost(reinterpret_cast<void **>(&image), pixel_count));

  auto st = chrono::steady_clock::now();
  cuda_check(cudaMalloc(reinterpret_cast<void **>(&device_image), pixel_count));
  for (int block = 0; block < num_blocks; block++) {
    const int start = block * HEIGHT / num_blocks;
    const int end = (block + 1) * HEIGHT / num_blocks;
    const size_t offset = static_cast<size_t>(start) * WIDTH;
    const size_t bytes = static_cast<size_t>(end - start) * WIDTH;
    launch_mandelbrot(device_image, start, end);
    cuda_check(cudaMemcpy(image + offset, device_image + offset, bytes,
                          cudaMemcpyDeviceToHost));
  }
  cuda_check(cudaFree(device_image));
  auto et = chrono::steady_clock::now();
  printf("Time: %lf seconds.\n", chrono::duration<double>(et-st).count());

  FILE *fp = fopen("image.pgm", "wb");
  if (fp == nullptr) {
    perror("image.pgm");
    cuda_check(cudaFreeHost(image));
    return EXIT_FAILURE;
  }
  fprintf(fp, "P5\n#comment\n%d %d\n%d\n", WIDTH, HEIGHT, MAX_COLOR);
  fwrite(image, sizeof(*image), pixel_count, fp);
  fclose(fp);
  cuda_check(cudaFreeHost(image));
  return EXIT_SUCCESS;
}
