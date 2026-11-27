#!/bin/bash
#SBATCH --job-name=linalg_profile
#SBATCH --partition=gpu01,gpu02,gpu03,gpu04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=profile_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
module load cuda/11.3
nvidia-smi
nsys --version
make clean
make ARCH="${ARCH:-sm_80}" NVCC="nvcc -ccbin /usr/bin/g++"
dir="runs/${SLURM_JOB_ID}"
mkdir -p "$dir"
for op in gemm gemv transpose; do
    nsys profile --trace=cuda --sample=none -o "$dir/$op" "./$op/$op" | tee "$dir/${op}_output.txt"
    grep -q 'All tests passed' "$dir/${op}_output.txt"
    if [[ -f "$dir/$op.nsys-rep" ]]; then rep="$dir/$op.nsys-rep"; else rep="$dir/$op.qdrep"; fi
    nsys stats "$rep" > "$dir/${op}_summary.txt"
done
