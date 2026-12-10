#include <stdio.h>
#include <mpi.h>

#include "boundary.h"
#include "jacobi.h"

//grid is parallelised in the x direction

void boundarypsi(double **psi, int m, int n,
		 int b, int h, int w, MPI_Comm comm)
{

  int size, rank,i,j;
  int istart, istop;

  MPI_Comm_size(comm,&size);
  MPI_Comm_rank(comm,&rank);

  istart = m*rank + 1;
  istop = istart + m -1;

  //BCs on bottom edge

  for (i=b+1;i<=b+w-1;i++)
    {
      if (i >= istart && i <= istop)
	{
	  psi[i-istart+1][0] = (double)(i-b);
        }
    }

  for (i=b+w;i<=m*size;i++)
    {
      if (i >= istart && i <= istop)
	{
	  psi[i-istart+1][0] = (double)(w);
	}
    }

  //BCS on RHS

  if (rank == size-1)
    {
      for (j=1; j <= h; j++)
	{
	  psi[m+1][j] = (double) w;
	}

      for (j=h+1;j<=h+w-1; j++)
	{
	  psi[m+1][j]=(double)(w-j+h);
	}
    }
}

void haloswap(double *device, double **host, int m, int n, MPI_Comm comm)
{
  int rank, size;
  int tag=1;

  MPI_Status status;

  MPI_Comm_rank(comm,&rank);
  MPI_Comm_size(comm,&size);


  if (size == 1) return;

  int left = rank > 0 ? rank-1 : MPI_PROC_NULL;
  int right = rank < size-1 ? rank+1 : MPI_PROC_NULL;
  size_t stride = (size_t)n+2;
  size_t bytes = (size_t)n * sizeof(double);

  CUDA_CHECK(cudaDeviceSynchronize());

  if (right != MPI_PROC_NULL)
    CUDA_CHECK(cudaMemcpy(&host[m][1], device + m*stride + 1, bytes,
                          cudaMemcpyDeviceToHost));
  MPI_Sendrecv(&host[m][1], n, MPI_DOUBLE, right, tag,
               &host[0][1], n, MPI_DOUBLE, left, tag, comm, &status);
  if (left != MPI_PROC_NULL)
    CUDA_CHECK(cudaMemcpy(device + 1, &host[0][1], bytes,
                          cudaMemcpyHostToDevice));

  if (left != MPI_PROC_NULL)
    CUDA_CHECK(cudaMemcpy(&host[1][1], device + stride + 1, bytes,
                          cudaMemcpyDeviceToHost));
  MPI_Sendrecv(&host[1][1], n, MPI_DOUBLE, left, tag,
               &host[m+1][1], n, MPI_DOUBLE, right, tag, comm, &status);
  if (right != MPI_PROC_NULL)
    CUDA_CHECK(cudaMemcpy(device + (m+1)*stride + 1, &host[m+1][1], bytes,
                          cudaMemcpyHostToDevice));
}
