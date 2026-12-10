# CFD MPI CPU

This is the non-offloaded C/MPI baseline. It retains MPI domain decomposition, halo exchanges, and collective reductions, but does not use OpenACC, CUDA, or GPU binding.

The complete Apache 2.0 license is provided in `LICENSE`.

Source `../modules.sh` before building or submitting the job. See the parent
README for the CUDA exercise and CPU/GPU comparison commands.
