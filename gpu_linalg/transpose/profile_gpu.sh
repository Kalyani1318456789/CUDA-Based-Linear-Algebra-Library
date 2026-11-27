#!/bin/bash
#SBATCH --job-name=transpose_profile
#SBATCH --partition=gpu01,gpu02,gpu03,gpu04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=transpose_%j.log
set -eo pipefail
module load cuda/11.3
cd "${SLURM_SUBMIT_DIR}"
nvidia-smi
mkdir -p "runs/${SLURM_JOB_ID}"
dir="runs/${SLURM_JOB_ID}"
nvcc -ccbin /usr/bin/g++ -O3 -std=c++14 -arch="${ARCH:-sm_80}" transpose.cu -o "$dir/transpose"
nsys profile --trace=cuda --sample=none -o "$dir/transpose" "$dir/transpose" | tee "$dir/transpose_output.txt"
if [[ -f "$dir/transpose.nsys-rep" ]]; then rep="$dir/transpose.nsys-rep"; else rep="$dir/transpose.qdrep"; fi
nsys stats "$rep" > "$dir/transpose_summary.txt"
