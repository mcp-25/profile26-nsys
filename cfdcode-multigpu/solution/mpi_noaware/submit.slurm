#!/bin/bash
#SBATCH --nodes=1               # number of nodes
#SBATCH --ntasks-per-node=4     # number of tasks per node
#SBATCH --cpus-per-task=8       # CPU cores per MPI rank
#SBATCH --gres=gpu:4            # this refers to the number of requested gpus per node, and can vary between 1 and 4
#SBATCH --time 00:10:00         # format: HH:MM:SS
#SBATCH -p boost_usr_prod
#SBATCH -q boost_qos_dbg
#SBATCH --job-name=mpi-nogpudirect

source ../../../modules.sh &&
make &&
nsys profile --trace=cuda,mpi --output="mpi_noaware-${SLURM_JOB_ID:-manual}" mpirun ./cfd 50 500

