#ifndef JACOBI_H
#define JACOBI_H

#include <cuda_runtime.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

enum { CUDA_BLOCK_SIZE = 256, CUDA_MAX_BLOCKS = 1024 };

inline void cuda_check(cudaError_t status, const char *operation,
											 const char *file, int line)
{
	if (status != cudaSuccess)
		{
			fprintf(stderr, "%s:%d: %s: %s\n", file, line, operation,
							cudaGetErrorString(status));
			MPI_Abort(MPI_COMM_WORLD, 1);
			abort();
		}
}

#define CUDA_CHECK(operation) cuda_check((operation), #operation, __FILE__, __LINE__)

void jacobistep(double *psinew, const double *psi, int m, int n);
void copyinterior(double *psi, const double *psinew, int m, int n);
double deltasq(const double *newarr, const double *oldarr, int m, int n,
							 double *workspace);

#endif
