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

__global__ void jacobi_kernel(double *next, const double *psi, int m, int n)
{
  int row = blockIdx.x * blockDim.x + threadIdx.x + 1;
  if (row <= m)
    {
      size_t stride = (size_t)n + 2;
      for (int col = 1; col <= n; col++)
        {
          size_t index = row * stride + col;
          next[index] = 0.25 * (psi[index-stride] + psi[index+stride]
                                + psi[index-1] + psi[index+1]);
        }
    }
}

__global__ void copy_kernel(double *psi, const double *next, int m, int n)
{
  int row = blockIdx.x * blockDim.x + threadIdx.x + 1;
  if (row <= m)
    {
      size_t stride = (size_t)n + 2;
      for (int col = 1; col <= n; col++)
        psi[row * stride + col] = next[row * stride + col];
    }
}

void jacobistep_cuda(double **psinew, double **psi, int m, int n)
{
  double *device_psi, *device_next;
  size_t bytes = ((size_t)m + 2) * ((size_t)n + 2) * sizeof(double);
  nvtxRangePushA("jacobi");
  cuda_check(cudaMalloc((void **)&device_psi, bytes));
  cuda_check(cudaMalloc((void **)&device_next, bytes));
  cuda_check(cudaMemcpy(device_psi, psi[0], bytes, cudaMemcpyHostToDevice));
  cuda_check(cudaMemset(device_next, 0, bytes));
  jacobi_kernel<<<(m + 255) / 256, 256>>>(device_next, device_psi, m, n);
  cuda_check(cudaGetLastError());
  cuda_check(cudaMemcpy(psinew[0], device_next, bytes, cudaMemcpyDeviceToHost));
  cuda_check(cudaFree(device_next));
  cuda_check(cudaFree(device_psi));
  nvtxRangePop();
}

void copyback_cuda(double **psi, double **psinew, int m, int n)
{
  double *device_psi, *device_next;
  size_t bytes = ((size_t)m + 2) * ((size_t)n + 2) * sizeof(double);
  nvtxRangePushA("copyback");
  cuda_check(cudaMalloc((void **)&device_psi, bytes));
  cuda_check(cudaMalloc((void **)&device_next, bytes));
  cuda_check(cudaMemcpy(device_psi, psi[0], bytes, cudaMemcpyHostToDevice));
  cuda_check(cudaMemcpy(device_next, psinew[0], bytes, cudaMemcpyHostToDevice));
  copy_kernel<<<(m + 255) / 256, 256>>>(device_psi, device_next, m, n);
  cuda_check(cudaGetLastError());
  cuda_check(cudaMemcpy(psi[0], device_psi, bytes, cudaMemcpyDeviceToHost));
  cuda_check(cudaFree(device_next));
  cuda_check(cudaFree(device_psi));
  nvtxRangePop();
}