#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <stdio.h>
#include <stdlib.h>

#include "jacobi.h"

static void cuda_check(cudaError_t status)
{
  if (status != cudaSuccess)
    {
      fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
      abort();
    }
}

static const int reduction_threads = 256;

__global__ void error_partial_kernel(const double *next, const double *psi,
                                     double *partial_errors, int m, int n)
{
  __shared__ double sums[reduction_threads];
  unsigned int lane = threadIdx.x;
  size_t cells = (size_t)m * n;
  size_t step = (size_t)blockDim.x * gridDim.x;
  double sum = 0.0;

  for (size_t cell = (size_t)blockIdx.x * blockDim.x + lane;
       cell < cells; cell += step)
    {
      size_t index = (cell / n + 1) * ((size_t)n + 2) + cell % n + 1;
      double difference = next[index] - psi[index];
      sum += difference * difference;
    }

  sums[lane] = sum;
  __syncthreads();
  for (unsigned int offset = blockDim.x / 2; offset > 0; offset /= 2)
    {
      if (lane < offset)
        sums[lane] += sums[lane + offset];
      __syncthreads();
    }
  if (lane == 0)
    partial_errors[blockIdx.x] = sums[0];
}

__global__ void error_sum_kernel(const double *partial_errors, double *error,
                                 int count)
{
  __shared__ double sums[reduction_threads];
  unsigned int lane = threadIdx.x;
  double sum = 0.0;

  for (int partial = lane; partial < count; partial += blockDim.x)
    sum += partial_errors[partial];

  sums[lane] = sum;
  __syncthreads();
  for (unsigned int offset = blockDim.x / 2; offset > 0; offset /= 2)
    {
      if (lane < offset)
        sums[lane] += sums[lane + offset];
      __syncthreads();
    }
  if (lane == 0)
    *error = sums[0];
}

__global__ void jacobi_kernel(double *next, const double *psi, int m, int n)
{
  int col = blockIdx.x * blockDim.x + threadIdx.x + 1;
  int row = blockIdx.y * blockDim.y + threadIdx.y + 1;
  if (row <= m && col <= n)
    {
      size_t stride = (size_t)n + 2;
      size_t index = row * stride + col;
      next[index] = 0.25 * (psi[index-stride] + psi[index+stride]
                            + psi[index-1] + psi[index+1]);
    }
}

__global__ void copy_kernel(double *psi, const double *next, int m, int n)
{
  int col = blockIdx.x * blockDim.x + threadIdx.x + 1;
  int row = blockIdx.y * blockDim.y + threadIdx.y + 1;
  if (row <= m && col <= n)
    {
      size_t index = row * ((size_t)n + 2) + col;
      psi[index] = next[index];
    }
}

void cuda_initialize(JacobiCuda *device, double **psi, int m, int n)
{
  size_t bytes = ((size_t)m + 2) * ((size_t)n + 2) * sizeof(double);
  nvtxRangePushA("upload");
  cuda_check(cudaMalloc((void **)&device->psi, bytes));
  cuda_check(cudaMalloc((void **)&device->next, bytes));
  cuda_check(cudaMalloc((void **)&device->error, sizeof(double)));
  cuda_check(cudaMemcpy(device->psi, psi[0], bytes, cudaMemcpyHostToDevice));
  cuda_check(cudaMemset(device->next, 0, bytes));
  size_t blocks = ((size_t)m * n + reduction_threads - 1) / reduction_threads;
  device->reduction_blocks = blocks > 1024 ? 1024 : (int)blocks;
  cuda_check(cudaMalloc((void **)&device->partial_errors,
                        device->reduction_blocks * sizeof(double)));
  nvtxRangePop();
}

void jacobistep_cuda(JacobiCuda *device, int m, int n)
{
  dim3 block(32, 8);
  dim3 grid((n + block.x - 1) / block.x, (m + block.y - 1) / block.y);
  nvtxRangePushA("jacobi");
  jacobi_kernel<<<grid, block>>>(device->next, device->psi, m, n);
  cuda_check(cudaGetLastError());
  nvtxRangePop();
}

double deltasq_cuda(JacobiCuda *device, int m, int n)
{
  double result;
  nvtxRangePushA("deltasq");
  error_partial_kernel<<<device->reduction_blocks, reduction_threads>>>(
    device->next, device->psi, device->partial_errors, m, n);
  cuda_check(cudaGetLastError());
  error_sum_kernel<<<1, reduction_threads>>>(device->partial_errors,
                                            device->error,
                                            device->reduction_blocks);
  cuda_check(cudaGetLastError());
  cuda_check(cudaMemcpy(&result, device->error, sizeof(double),
                        cudaMemcpyDeviceToHost));
  nvtxRangePop();
  return result;
}

void copyback_cuda(JacobiCuda *device, int m, int n)
{
  dim3 block(32, 8);
  dim3 grid((n + block.x - 1) / block.x, (m + block.y - 1) / block.y);
  nvtxRangePushA("copyback");
  copy_kernel<<<grid, block>>>(device->psi, device->next, m, n);
  cuda_check(cudaGetLastError());
  nvtxRangePop();
}

void cuda_finalize(JacobiCuda *device, double **psi, int m, int n)
{
  size_t bytes = ((size_t)m + 2) * ((size_t)n + 2) * sizeof(double);
  nvtxRangePushA("download");
  cuda_check(cudaMemcpy(psi[0], device->psi, bytes, cudaMemcpyDeviceToHost));
  cuda_check(cudaFree(device->partial_errors));
  cuda_check(cudaFree(device->error));
  cuda_check(cudaFree(device->next));
  cuda_check(cudaFree(device->psi));
  nvtxRangePop();
}