# GPU Linear Algebra Library

This is a small CUDA project where we implemented three common linear algebra operations: matrix multiplication (GEMM), matrix-vector multiplication (GEMV), and matrix transpose.

For each operation, we included a CPU version and a GPU version. This makes it easier to check the results and compare how long each implementation takes. The code supports both single precision (`float` / FP32) and double precision (`double` / FP64).

## What we implemented

- **GEMM:** Multiplies two matrices. We implemented a basic CUDA kernel and another version that uses shared memory and tiling.
- **GEMV:** Multiplies a matrix by a vector. Each GPU thread computes one element of the output vector.
- **Transpose:** Swaps the rows and columns of a matrix. We have a basic version and a shared-memory version. The shared-memory tile includes padding to reduce bank conflicts.

There is a separate source file and README for each operation.

## Project structure

```text
gpu_linalg/
├── gemm/
│   ├── gemm.cu
│   ├── output/
│   └── reports/
├── gemv/
│   ├── gemv.cu
│   ├── output/
│   └── reports/
├── transpose/
│   ├── transpose.cu
│   ├── output/
│   └── reports/
├── reports/
├── Makefile
├── run_gpu.sh
└──profile_gpu.sh
```

The `output` directories contain the program outputs. The `reports` directories contain the Nsight Systems profiling reports and their summaries.

## Running on Bhavani

First, log in to Bhavani and go to the project directory. You can use `sinfo` to see the available partitions:

```bash
sinfo
```

The GPU partitions listed during our work were `gpu01`, `gpu02`, `gpu03`, and `gpu04`. The `normal` partition was listed as well. A partition may be busy, so an interactive request can stay in the queue until a GPU becomes available.

To request an interactive session with one GPU, for example:

```bash
srun --partition=gpu04 --gres=gpu:1 --ntasks=1 \
     --cpus-per-task=2 --time=00:30:00 --pty bash
```

If the job is waiting, check the queue. You can try another available GPU partition if needed.

After the job starts, load CUDA:

```bash
module load cuda/11.3
```

Then check whether the GPU is available:

```bash
nvidia-smi
```

## Building

First, go to the gpu_linalg directory from the repository root:

```bash
cd gpu_linalg
```
Clean any previously compiled files and build the project:

```bash
make clean
make ARCH=sm_80 NVCC="nvcc -ccbin /usr/bin/g++"
```

The `ARCH` value should match the GPU assigned to your job. Here, `sm_80` is used for compute capability 8.0 GPUs. If your allocated GPU has a different compute capability, change the architecture flag accordingly.

If you only want to build one program, use the corresponding command:

```bash
make ARCH=sm_80 gemm/gemm
make ARCH=sm_80 gemv/gemv
make ARCH=sm_80 transpose/transpose
```

## Running

To run all three programs:

```bash
make run
```

You can also run them one by one:

```bash
./gemm/gemm
./gemv/gemv
./transpose/transpose
```

Each program runs its correctness tests and then prints the timing results.

For a batch job, submit the Slurm script:

```bash
sbatch run_gpu.sh
```

To check whether the job is running or still waiting:

```bash
squeue -u "$USER"
```

If the job is pending, it has not started yet. Once it finishes, check the Slurm output and the output files for the test results.

## Correctness tests

The recorded runs show 20 passing tests across the three operations:

| Operation | Tests |
|---|---:|
| GEMM | 8 |
| GEMV | 4 |
| Transpose | 8 |
| **Total** | **20** |

The tests include both FP32 and FP64 cases. GEMM and transpose also test non-square matrices. The recorded output ends with `All tests passed`.

## Benchmark results

These are the benchmark timings recorded for the project:

| Operation | Precision | Input size | CPU time (ms) | Basic GPU (ms) | Optimized GPU (ms) |
|---|---|---:|---:|---:|---:|
| GEMM | FP32 | 1024 × 1024 | 3630.80 | 9.188 | 5.794 |
| GEMM | FP64 | 1024 × 1024 | 3560.13 | 20.816 | 10.321 |
| GEMV | FP32 | 4096 × 4096 | 25.316 | 0.7340 | — |
| GEMV | FP64 | 4096 × 4096 | 26.944 | 0.8750 | — |
| Transpose | FP32 | 4096 × 4096 | 225.416 | 1.1971 | 0.8411 |
| Transpose | FP64 | 4096 × 4096 | 249.394 | 2.0595 | 1.4129 |

For GEMM, the optimized result is from the tiled kernel. For transpose, it is from the shared-memory kernel. GEMV has one GPU implementation, so there is no separate optimized result for it.

Execution times can change depending on the GPU, system load, compiler settings, and input size. The table is included to show the difference between the CPU and GPU implementations and between the basic and optimized kernels.

## Profiling

We used Nsight Systems to inspect the CUDA execution. To run the profiling script through Slurm:

```bash
sbatch profile_gpu.sh
```

The profiling reports and text summaries are saved in the `reports` directories. You can view the summaries from the command line with:

```bash
nsys stats reports/gemm.nsys-rep
nsys stats reports/gemv.nsys-rep
nsys stats reports/transpose.nsys-rep
```

## A few notes

Keeping the CPU and GPU versions together helped us check correctness and compare execution times. Having both basic and optimized kernels also makes it easier to see the effect of shared-memory tiling in GEMM and transpose.

When running the project again, keep the output and profiling files from each run so the results can be checked later.
