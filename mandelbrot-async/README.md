# Asynchronous Mandelbrot: CUDA

This exercise follows the Mandelbrot example from NVIDIA's [OpenACC Best Practices Guide](https://github.com/OpenACC/openacc-best-practices-guide/tree/main/examples/mandelbrot), using explicit CUDA kernels and streams instead of OpenACC directives. Each GPU thread computes one pixel. The aim is to overlap image downloads with computation without changing the image calculation.

All stages generate a `16384 x 16384` image, using at most 50 iterations per pixel. Dimensions, iteration limit and complex-plane bounds are defined in each stage's `constants.h`. The pixel buffer occupies 256 MiB on the device and another 256 MiB in pinned host memory.

| Directory | Stage |
| --- | --- |
| [start](start/) | One whole-image kernel followed by a synchronous download |
| [solution/block](solution/block/) | Eight row chunks, each computed and downloaded synchronously |
| [solution/async](solution/async/) | Row chunks distributed across CUDA streams |

## Before Starting

The build requires the CUDA Toolkit with `nvcc`. Profiling requires Nsight Systems. No CUB, Thrust or OpenACC runtime is used.

Check the module names in [modules.sh](modules.sh) before sourcing it; the job scripts source this file too. `CCU` selects the GPU compute capability without a decimal point. The examples below use `80`; choose the value appropriate for the execution GPU.

Submit each job from its own stage directory:

```bash
sbatch submit.job
```

Each job builds before profiling and runs only if the build succeeds. 

## Whole-Image Offload

The starting version separates the host program in [main.cpp](start/main.cpp) from the device calculation in [mandelbrot.cpp](start/mandelbrot.cpp).

The supplied implementation uses `32 x 8` threads per CUDA block. Neighbouring threads along x write adjacent columns in the row-major image. Host memory is allocated with `cudaMallocHost` in every stage, keeping the memory type consistent for the later comparison.

The job writes `start-cuda.nsys-rep`. Its profiling command, run from `start`, is:

```bash
nsys profile --trace=cuda,osrt --output=start-cuda ./exe
```

- How long does the timed GPU phase take?
- How much time is spent executing the kernel and downloading the image?
- Is any computation running during the download?
- Can the image be downloaded in parts before the whole calculation finishes?

## Synchronous Chunking

Divide the image into horizontal chunks. Here, a chunk is a range of image rows, not a CUDA thread block. The completed stage is in [solution/block](solution/block/).

1. Split the rows into eight chunks. Calculate each chunk's first and past-the-end row.
2. Launch the same pixel kernel for one chunk at a time.
3. Download that chunk immediately after its kernel, using the matching buffer offset and byte count.
4. Keep both the full device buffer and pinned host buffer allocated across all chunks.

Submit the jobscript and inspect the traces:

- Does splitting the image change the time to solution?
- How many kernel launches and downloads appear in the timeline?
- Why does this version still serialize computation and downloads?

## Asynchronous Chunking

Replace the synchronous schedule with multiple CUDA streams. The completed stage is in [solution/async](solution/async/).

1. Create streams with `cudaStreamCreateWithFlags` and `cudaStreamNonBlocking`.
2. Assign chunk `block` to stream `block % num_streams`.
3. Launch the chunk's kernel and enqueue its `cudaMemcpyAsync` download in that same stream. Stream ordering ensures the download waits for its own kernel.
4. Use pinned host memory so the transfer can proceed asynchronously.
5. Synchronize every stream before stopping the timer, releasing buffers or writing the image.

Chunks use disjoint row ranges in both buffers. Different streams can therefore process different chunks without sharing writable pixels. Multiple streams permit overlap; whether overlap occurs, and whether it improves runtime, depends on the GPU and the workload.

The executable accepts `[num_blocks [num_streams]]`, defaulting to eight chunks and two streams. These arguments change scheduling, not image dimensions. From `solution/async`, submit the default configuration with `sbatch submit.job`, or select another configuration through the environment:

```bash
NUM_BLOCKS=16 NUM_STREAMS=4 sbatch submit.job
```

The report is `async-cuda.nsys-rep`.

- How many CUDA streams appear in the trace?
- Do downloads overlap kernels belonging to other chunks?
- Does the asynchronous version improve the total elapsed time?
- What happens with one stream? What changes when the number of streams exceeds the number of chunks?
- How do chunk size and stream count affect launch overhead and overlap?

 existing report before profiling another configuration. Reports without a `-cuda` suffix were copied from the original exercise and do not describe these kernels. Further implementation details are in the [solution guide](solution/README.md).
