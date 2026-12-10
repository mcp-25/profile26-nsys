# Software stack shared by compilation and jobscripts: source this file, do not execute it
module purge
module load /leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/gcc-8.5.0/nvhpc-25.11-ayzlbce6ohpmv72ncfv4ogitmppp2usq/modulefiles/nvhpc-hpcx-cuda12/25.11
export CUDA_HOME=/leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/gcc-8.5.0/nvhpc-25.11-ayzlbce6ohpmv72ncfv4ogitmppp2usq/Linux_x86_64/25.11/cuda/12.9
export NVHPC_CUDA_HOME=$CUDA_HOME

# Compute capability used by the Makefile (Leonardo Booster: NVIDIA A100 -> 80)
export CCU=80
# CUDA version used by the Makefile (must be shipped with the loaded nvhpc)
export CUV=12.9
