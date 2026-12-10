#include "jacobi.h"

static int blockcount(size_t count)
{
  size_t blocks = (count + CUDA_BLOCK_SIZE - 1) / CUDA_BLOCK_SIZE;
  return blocks < CUDA_MAX_BLOCKS ? (int)blocks : CUDA_MAX_BLOCKS;
}

__global__ void jacobi_kernel(double *psinew, const double *psi, int m, int n)
{
  size_t stride = (size_t)n + 2;
  for (size_t cell = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
       cell < (size_t)m * n; cell += (size_t)blockDim.x * gridDim.x)
    {
      size_t offset = (cell / n + 1) * stride + cell % n + 1;
      psinew[offset] = 0.25 * (psi[offset - stride] + psi[offset + stride]
                              + psi[offset - 1] + psi[offset + 1]);
    }
}

__global__ void copy_kernel(double *psi, const double *psinew, int m, int n)
{
  size_t stride = (size_t)n + 2;
  for (size_t cell = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
       cell < (size_t)m * n; cell += (size_t)blockDim.x * gridDim.x)
    {
      size_t offset = (cell / n + 1) * stride + cell % n + 1;
      psi[offset] = psinew[offset];
    }
}

__global__ void delta_kernel(const double *newarr, const double *oldarr,
                             int m, int n, double *partial)
{
  __shared__ double sums[CUDA_BLOCK_SIZE];
  unsigned int lane = threadIdx.x;
  size_t stride = (size_t)n + 2;
  double sum = 0.0;
  for (size_t cell = (size_t)blockIdx.x * blockDim.x + lane;
       cell < (size_t)m * n; cell += (size_t)blockDim.x * gridDim.x)
    {
      size_t offset = (cell / n + 1) * stride + cell % n + 1;
      double difference = newarr[offset] - oldarr[offset];
      sum += difference * difference;
    }
  sums[lane] = sum;
  __syncthreads();
  for (unsigned int offset = blockDim.x / 2; offset > 0; offset /= 2)
    {
      if (lane < offset) sums[lane] += sums[lane + offset];
      __syncthreads();
    }
  if (lane == 0) partial[blockIdx.x] = sums[0];
}

__global__ void sum_kernel(const double *partial, int count, double *result)
{
  __shared__ double sums[CUDA_BLOCK_SIZE];
  unsigned int lane = threadIdx.x;
  double sum = 0.0;
  for (int index = lane; index < count; index += blockDim.x)
    sum += partial[index];
  sums[lane] = sum;
  __syncthreads();
  for (unsigned int offset = blockDim.x / 2; offset > 0; offset /= 2)
    {
      if (lane < offset) sums[lane] += sums[lane + offset];
      __syncthreads();
    }
  if (lane == 0) *result = sums[0];
}

void jacobistep(double *psinew, const double *psi, int m, int n)
{
  jacobi_kernel<<<blockcount((size_t)m * n), CUDA_BLOCK_SIZE>>>(psinew, psi, m, n);
  CUDA_CHECK(cudaGetLastError());
}

void copyinterior(double *psi, const double *psinew, int m, int n)
{
  copy_kernel<<<blockcount((size_t)m * n), CUDA_BLOCK_SIZE>>>(psi, psinew, m, n);
  CUDA_CHECK(cudaGetLastError());
}

double deltasq(const double *newarr, const double *oldarr, int m, int n,
               double *workspace)
{
  int blocks = blockcount((size_t)m * n);
  double result;
  delta_kernel<<<blocks, CUDA_BLOCK_SIZE>>>(newarr, oldarr, m, n, workspace);
  CUDA_CHECK(cudaGetLastError());
  sum_kernel<<<1, CUDA_BLOCK_SIZE>>>(workspace, blocks, workspace + CUDA_MAX_BLOCKS);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(&result, workspace + CUDA_MAX_BLOCKS, sizeof(double),
                        cudaMemcpyDeviceToHost));
  return result;
}
