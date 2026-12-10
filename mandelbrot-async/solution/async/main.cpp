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
#include <vector>
#include "mandelbrot.h"
#include "constants.h"

using namespace std;

int main(int argc, char **argv) {
  int num_blocks = 8;
  int num_streams = 2;
  if (argc > 3 || (argc > 1 && (num_blocks = atoi(argv[1])) < 1) ||
      (argc > 2 && (num_streams = atoi(argv[2])) < 1) || num_blocks > HEIGHT) {
    fprintf(stderr, "Usage: exe [num_blocks [num_streams]]\n");
    return EXIT_FAILURE;
  }

  const size_t pixel_count = static_cast<size_t>(WIDTH) * HEIGHT;
  unsigned char *image, *device_image;
  cuda_check(cudaMallocHost(reinterpret_cast<void **>(&image), pixel_count));
  vector<cudaStream_t> streams(num_streams);

  printf("Blocks: %d, streams: %d\n", num_blocks, num_streams);
  auto st = chrono::steady_clock::now();
  cuda_check(cudaMalloc(reinterpret_cast<void **>(&device_image), pixel_count));
  for (int stream = 0; stream < num_streams; stream++) {
    cuda_check(cudaStreamCreateWithFlags(&streams[stream], cudaStreamNonBlocking));
  }
  for (int block = 0; block < num_blocks; block++) {
    const int start = block * HEIGHT / num_blocks;
    const int end = (block + 1) * HEIGHT / num_blocks;
    const size_t offset = static_cast<size_t>(start) * WIDTH;
    const size_t bytes = static_cast<size_t>(end - start) * WIDTH;
    cudaStream_t stream = streams[block % num_streams];
    launch_mandelbrot(device_image, start, end, stream);
    cuda_check(cudaMemcpyAsync(image + offset, device_image + offset, bytes,
                               cudaMemcpyDeviceToHost, stream));
  }
  for (int stream = 0; stream < num_streams; stream++) {
    cuda_check(cudaStreamSynchronize(streams[stream]));
    cuda_check(cudaStreamDestroy(streams[stream]));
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
