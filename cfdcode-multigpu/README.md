# CFD Multi-GPU hands on

This exercise implements the C/MPI Jacobi solver with explicit CUDA kernels.

| Directory | Computation | MPI halo buffers |
| --- | --- | --- |
| `mpi-cpu` | CPU reference | Host memory |
| `solution/mpi_noaware` | CUDA kernels | Host staging with `cudaMemcpy` |
| `solution/mpi_aware` | CUDA kernels | Device memory, requiring CUDA-aware MPI |

## Build

The GPU Makefiles use `nvcc` and query `mpicc` for OpenMPI include paths and libraries. Existing `.c` files are compiled as CUDA C++ with `-x cu`; they contain no offload directives. `CCU=80` targets the A100 GPUs on [Leonardo Booster](https://docs.hpc.cineca.it/hpc/leonardo.html).

## CUDA Implementation

1. `cfd.c` obtains each rank's node-local index with `MPI_Comm_split_type`, then selects a visible device with `cudaSetDevice(localrank % num_dev)`.
2. Host-side initialization sets the fixed boundary values and normalization. `cudaMalloc` allocates flat device arrays, and one initial `cudaMemcpy` transfers the initialized field to the GPU.
3. `jacobi.c` launches `jacobi_kernel` for the stencil and `copy_kernel` for the interior copy. Boundaries are not overwritten by either kernel.
4. `delta_kernel` and `sum_kernel` compute the squared-update reduction on the GPU. Only its scalar result is copied to the host before `MPI_Allreduce`.
5. `boundary.c` synchronizes GPU work before exchanging halo rows. Both variants use two `MPI_Sendrecv` calls; `MPI_PROC_NULL` preserves physical boundaries.
6. CUDA allocations are released with `cudaFree`. CUDA API and kernel-launch failures abort the MPI job with a diagnostic.

In `mpi_noaware`, outgoing halo rows are copied to host buffers before MPI and incoming rows are copied back to device memory afterward. In `mpi_aware`, MPI receives device addresses directly, without application-side staging copies.
This requires a CUDA-aware MPI build and compatible runtime transport support; passing device pointers alone does not guarantee GPUDirect RDMA.

## Run And Profile

Run workloads only inside Slurm compute allocations. From either GPU solution directory, submit the supplied job script:

```bash
cd solution/mpi_noaware
sbatch submit.slurm
cd ../mpi_aware
sbatch submit.slurm
```

The jobs keep the supplied one-node, four-rank, four-GPU allocation and input `5 2`. Supply your project account at submission when required. They build first and profile CUDA and MPI activity with Nsight Systems, producing `mpi_noaware.nsys-rep` and `mpi_aware.nsys-rep`. Existing reports are not automatically overwritten. Increase the iteration count equally in both scripts for timing studies after correctness has been checked.

Both GPU executables were compiled and linked on the login node with the local
module stack. GPU numerical checks, memory checking, and CUDA-aware MPI runtime
validation require a compute allocation and have not yet been run.
