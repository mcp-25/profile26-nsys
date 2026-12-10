# CFD single GPU: CUDA

This exercise starts from the [CFD code by David Henty](https://github.com/davidhenty/cfd/tree/master) and follows a stream-function solver on a regular 2D grid. The aim is to port the Jacobi iteration to CUDA, then use Nsight Systems to understand where the time goes.

The CPU version is in [start](start/). The completed stages are in [solution](solution/):

| Directory | Stage |
| --- | --- |
| `nvtx` | CPU code with NVTX ranges |
| `filter` | CPU code, profiling only the main loop |
| `acc` | First CUDA version, with repeated data transfers |
| `optimize` | CUDA version with persistent device buffers and a GPU reduction |

The main program is [cfd.c](start/src/cfd.c). Boundary conditions are set in [boundary.c](start/src/boundary.c), the Jacobi update and error calculation are in [jacobi.c](start/src/jacobi.c), and output is handled by [cfdio.c](start/src/cfdio.c). [arraymalloc.c (start/src/arraymalloc.c) allocates each 2D field as a contiguous block, accessed through row pointers. The CUDA stages add a separate kernel source file.

## Before Starting

Check the module names in [modules.sh](modules.sh) against the software available on your system before sourcing it. The job scripts source this file too. 

```bash
source modules.sh
```

For the GPU stages, `CCU` selects the compute capability without the decimal point. The examples use `CCU=80` for Leonardo Booster.

## Reference Run

Start with the serial code in [start](start/).

1. Check that the Makefile enables optimisation and debug information (`-fast -g` with `nvc`).
2. Source the module file and compile with `make`.
3. From `start`, profile a run with scale factor `200` and `50` iterations:

```bash
nsys profile --backtrace=dwarf --output=start ./src/exe 200 50
```

Run the profile on a compute node using the supplied job script and inspect the output with the GUI on your local:

- How long does one iteration take according to the program output?
- Which two events have the largest self time in the report?
- Use the bottom-up view to find their callers. Are they part of the solver or the final output phase?

## Instrumentation

Add NVTX ranges around initialisation, the main loop, finalisation and the routines called in each iteration. Use `nvtxRangePushA` and `nvtxRangePop` from `<nvtx3/nvToolsExt.h>`. Keep the main-loop range name `mainloop`.

The completed CPU instrumentation is in [solution/nvtx](solution/nvtx/). Its Makefile uses `nvcc -O3 -g -lineinfo`.  

Add `--trace=osrt,nvtx` to the profiling command and write a separate report. Once the report is done, open it with the GUI on your local:

- Which phase accounts for most of the total runtime?
- How much time is spent in the main loop compared with writing the files?
- Which loops have independent iterations and could run on the GPU?

## Filtering

The output phase helps verify the result, but it doesn't need to appear in every profile. Restrict collection to the `mainloop` range by using nvtx ranges. From [solution/filter](solution/filter/), use:

```bash
nsys profile --trace=osrt,nvtx --backtrace=dwarf --output=filter-cuda \
  --capture-range=nvtx --capture-range-end=stop --nvtx-capture=mainloop \
  --env-var=NSYS_NVTX_PROFILER_REGISTER_ONLY=0 ./src/exe 200 50
```

- What is the duration of the captured region?
- Which routine now dominates the CPU samples?

## First CUDA Offload

This folder shows a not-so-efficient porting of the Jacobi update and the copy-back loop. Leave the error calculation on the CPU for now. The completed version is in [solution/acc](solution/acc/), with the kernels in [jacobi_cuda.cu](solution/acc/src/jacobi_cuda.cu).

Build and submit the jobscript

```bash
nsys profile --trace=cuda,nvtx,osrt --backtrace=dwarf --output=acc-cuda \
  --capture-range=nvtx --capture-range-end=stop --nvtx-capture=mainloop \
  --env-var=NSYS_NVTX_PROFILER_REGISTER_ONLY=0 ./src/exe 200 50
```

- Does the first CUDA version improve the iteration time?
- How much GPU time is spent in kernels and how much in memory transfers?
- How often are device buffers allocated and freed?
- What block and grid sizes are used? How many threads are available for a grid of this size?
- What happens on the GPU while the CPU executes `deltasq`?
- Do the final error and output fields agree with the CPU reference?

## Optimisation

Remove the repeated full-field transfers before tuning the kernels. The completed stage is in [solution/optimize](solution/optimize/).

Compile and run the job script from `solution/optimize`; it writes `optimize-cuda.nsys-rep`. Use the same input and allocation as for the first CUDA version.

- Are full-field transfers still present inside the iteration loop?
- Which operation synchronises the CPU convergence check with GPU work?
- What fraction of the captured time is now spent computing?

rows in the timeline to inspect execution. Also check for first-use CUDA and profiler overhead before drawing conclusions from a short run.

