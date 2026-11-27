#!/bin/bash
#SBATCH --job-name=gpu_linalg
#SBATCH --partition=gpu01,gpu02,gpu03,gpu04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=linalg_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
module load cuda/11.3
nvidia-smi
make clean
make ARCH="${ARCH:-sm_80}" NVCC="nvcc -ccbin /usr/bin/g++"
mkdir -p "runs/${SLURM_JOB_ID}"
for op in gemm gemv transpose; do
    "./$op/$op" | tee "runs/${SLURM_JOB_ID}/${op}_output.txt"
    grep -q 'All tests passed' "runs/${SLURM_JOB_ID}/${op}_output.txt"
done
