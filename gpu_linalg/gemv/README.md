# Matrix–vector multiplication (GEMV)

## Implementation

y[i] = sum over j of A[i,j] * x[j]. Each GPU thread computes one output row using a sequential dot product.

Total computational work: O(MN). Both float and double are supported.

## Build and run

From the project root on a compatible GPU environment:

```bash
make ARCH=sm_75 gemv/gemv
./gemv/gemv
```

Use `sm_80` for A30/A100 and the compatible host compiler described in the root README. Clean before changing architecture.

## Correctness

Four tests cover 100×77 and 1000×500 in FP32 and FP64.

## Recorded output (Tesla T4)

```text
GPU: Tesla T4

== Tests ==
[PASS] gemv fp32  100x77    max_err=9.54e-07
[PASS] gemv fp32 1000x500   max_err=5.72e-06
[PASS] gemv fp64  100x77    max_err=1.78e-15
[PASS] gemv fp64 1000x500   max_err=1.07e-14
All tests passed

== Timing ==
fp32 4096x4096 | CPU   25.316 ms | GPU   0.7340 ms | speedup   34.5x
fp64 4096x4096 | CPU   26.944 ms | GPU   0.8750 ms | speedup   30.8x
```

## Profiling interpretation

Recorded speedups are 34.5× (FP32) and 30.8× (FP64). The profiler records 13 launches per precision; FP64 accounts for 52.2% of aggregate GPU kernel time.

Original evidence: `../reports/gemv.nsys-rep`, `../reports/gemv.sqlite`, `../reports/gemv_summary.txt`. These profiler totals cover multiple launches and are not identical to the standalone benchmark timing.

## Individual Slurm jobs
From the `gemv/` directory, run `sbatch run_gpu.sh` or `sbatch profile_gpu.sh`. New results are stored in `runs/<job-id>/`. The `reports/` directory contains copies of the original Tesla T4 profiling artifacts.
