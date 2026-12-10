#!/bin/bash
#SBATCH --nodes=1               # number of nodes
#SBATCH --ntasks-per-node=4     # number of MPI ranks
#SBATCH --cpus-per-task=8       # CPU cores per rank
#SBATCH --time=00:10:00         # walltime HH:MM:SS
#SBATCH --job-name=mpi-cpu
#SBATCH --output=cfd.out        # job log
#SBATCH --exclusive
#SBATCH --partition=boost_usr_prod
#SBATCH -q boost_qos_dbg

source ../modules.sh &&
make &&
mpirun --map-by socket:PE=8 --rank-by core -np 4 ./cfd 50 500
