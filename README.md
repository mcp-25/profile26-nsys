# Nsight Systems hands-on

This folder contains hands-on examples for analyzing GPU applications with Nsight Systems. The exercises show how to read traces and distinguish computation time, data transfers, and communications to identify optimization opportunities.

## `cfdcode-onegpu`

A 2D CFD simulation of fluid flow in a cavity, based on Jacobi iterations. This copy contains a C starting point and CUDA solutions. Profiling is used to inspect mainly data transfers.

## `mandelbrot-async`

A C++/CUDA implementation that computes the Mandelbrot set to generate an image. The variants process the whole image or divide it into blocks; the asynchronous version uses multiple streams to overlap GPU computation with transfers of results back to the CPU. Nsight Systems is used to inspect the communication/computation overlap.

## `cfdcode-multigpu`

The distributed version of the CFD simulation: MPI processes compute subdomains and exchange halo regions with their neighbors. The GPU variants compare CPU-staged MPI transfers with CUDA-aware communication using GPU buffers directly, allowing users to identify awareness in MPI calls.




