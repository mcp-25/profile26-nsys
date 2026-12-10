#ifndef JACOBI_H
#define JACOBI_H

#include <stddef.h>

typedef struct {
	double *psi;
	double *next;
	double *error;
	double *partial_errors;
	int reduction_blocks;
} JacobiCuda;

void cuda_initialize(JacobiCuda *device, double **psi, int m, int n);
void jacobistep_cuda(JacobiCuda *device, int m, int n);
double deltasq_cuda(JacobiCuda *device, int m, int n);
void copyback_cuda(JacobiCuda *device, int m, int n);
void cuda_finalize(JacobiCuda *device, double **psi, int m, int n);

#endif
