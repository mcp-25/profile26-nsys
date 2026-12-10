#!/bin/bash
#SBATCH --nodes=1               # number of nodes
#SBATCH --ntasks-per-node=1     # number of tasks per node
#SBATCH --ntasks-per-socket=1   # number of tasks per socket
#SBATCH --cpus-per-task=1       # number of cores per task
#SBATCH --gres=gpu:1            # number of GPUs per node
#SBATCH --time 00:10:00         # walltime HH:MM:SS
#SBATCH --output=cfd.out        # job log
#SBATCH --partition=boost_usr_prod
#SBATCH --exclusive

# software stack
source ../../../modules.sh &&
make -C src &&

# Nsight Systems profiling
nsys profile --trace=osrt,nvtx --backtrace=dwarf \
	--output="nvtx-cuda-${SLURM_JOB_ID:-manual}" ./src/exe 200 50
