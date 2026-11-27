# Matrix transpose (TRANSPOSE)

## Implementation

B[j,i] = A[i,j]. The naive kernel directly swaps indices. The shared-memory kernel uses 16×16 tiles with padding to reduce shared-memory bank conflicts and improve global-memory access patterns.

Total computational work: O(MN). Both float and double are supported.

## Build and run

From the project root on a compatible GPU environment:

```bash
make ARCH=sm_75 transpose/transpose
./transpose/transpose
```

Use `sm_80` for A30/A100 and the compatible host compiler described in the root README. Clean before changing architecture.

## Correctness

Eight tests cover 64×64 and 45×70 in both precisions and both implementations; all report zero mismatches.

## Recorded output (Tesla T4)

```text
GPU: Tesla T4

== Tests ==
[PASS] transpose_naive    fp32  64x64   mismatches=0
[PASS] transpose_naive    fp32  45x70   mismatches=0
[PASS] transpose_shared   fp32  64x64   mismatches=0
[PASS] transpose_shared   fp32  45x70   mismatches=0
[PASS] transpose_naive    fp64  64x64   mismatches=0
[PASS] transpose_naive    fp64  45x70   mismatches=0
[PASS] transpose_shared   fp64  64x64   mismatches=0
[PASS] transpose_shared   fp64  45x70   mismatches=0
All tests passed

== Timing ==
fp32 4096x4096 | CPU  225.416 ms | naive   1.1971 ms ( 188.3x) | shared   0.8411 ms ( 268.0x)
fp64 4096x4096 | CPU  249.394 ms | naive   2.0595 ms ( 121.1x) | shared   1.4129 ms ( 176.5x)
```

## Profiling interpretation

The shared-memory kernel reduces recorded FP32 time from 1.1971 to 0.8411 ms and FP64 time from 2.0595 to 1.4129 ms. The profiler records 13 launches per kernel/precision; naive FP64 accounts for 38.0% of aggregate GPU kernel time.

Original evidence: `../reports/transpose.nsys-rep`, `../reports/transpose.sqlite`, `../reports/transpose_summary.txt`. These profiler totals cover multiple launches and are not identical to the standalone benchmark timing.

## Individual Slurm jobs
From the `transpose/` directory, run `sbatch run_gpu.sh` or `sbatch profile_gpu.sh`. New results are stored in `runs/<job-id>/`. The `reports/` directory contains copies of the original Tesla T4 profiling artifacts.
