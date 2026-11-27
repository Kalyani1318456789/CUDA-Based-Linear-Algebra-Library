# Matrix–matrix multiplication (GEMM)

## Implementation

C[i,j] = sum over k of A[i,k] * B[k,j]. The naive kernel assigns one output element to each thread. The tiled kernel uses 16×16 shared-memory tiles, synchronization and reuse of input elements to reduce repeated global-memory loads.

Total computational work: O(MNK). Both float and double are supported.

## Build and run

From the project root on a compatible GPU environment:

```bash
make ARCH=sm_75 gemm/gemm
./gemm/gemm
```

Use `sm_80` for A30/A100 and the compatible host compiler described in the root README. Clean before changing architecture.

## Correctness

Eight tests cover 64×64×64 and 37×53×29 in both precisions and both implementations.

## Recorded output (Tesla T4)

```text
GPU: Tesla T4

== Tests ==
[PASS] gemm_naive   fp32  64x 64x 64  max_err=1.91e-06
[PASS] gemm_naive   fp32  37x 53x 29  max_err=9.54e-07
[PASS] gemm_tiled   fp32  64x 64x 64  max_err=1.43e-06
[PASS] gemm_tiled   fp32  37x 53x 29  max_err=9.54e-07
[PASS] gemm_naive   fp64  64x 64x 64  max_err=2.66e-15
[PASS] gemm_naive   fp64  37x 53x 29  max_err=1.78e-15
[PASS] gemm_tiled   fp64  64x 64x 64  max_err=3.55e-15
[PASS] gemm_tiled   fp64  37x 53x 29  max_err=1.78e-15
All tests passed

== Timing ==
fp32 1024x1024 | CPU   3630.80 ms | naive    9.188 ms ( 395.2x) | tiled    5.794 ms ( 626.6x)
fp64 1024x1024 | CPU   3560.13 ms | naive   20.816 ms ( 171.0x) | tiled   10.321 ms ( 344.9x)
```

## Profiling interpretation

The tiled kernel reduces recorded FP32 time from 9.188 to 5.794 ms and FP64 time from 20.816 to 10.321 ms. The profiler records 13 launches per kernel/precision; naive FP64 accounts for 41.2% of aggregate GPU kernel time.

Original evidence: `../reports/gemm.nsys-rep`, `../reports/gemm.sqlite`, `../reports/gemm_summary.txt`. These profiler totals cover multiple launches and are not identical to the standalone benchmark timing.

## Individual Slurm jobs
From the `gemm/` directory, run `sbatch run_gpu.sh` or `sbatch profile_gpu.sh`. New results are stored in `runs/<job-id>/`. The `reports/` directory contains copies of the original Tesla T4 profiling artifacts.
