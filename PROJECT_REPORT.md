# Project Report - CUDA-Based Linear Algebra Library

## Objective

The aim of our project was to implement basic linear algebra operations on a GPU using CUDA and compare their performance with CPU implementations. We also wanted to understand how shared memory improves GPU performance.

## Implementation

We implemented three operations using CUDA C++. Each operation supports both single precision (FP32) and double precision (FP64).

- **GEMM:** In the basic version, each GPU thread calculates one element of the output matrix. In the optimized version, we divide the matrices into 16 x 16 tiles and use shared memory to reduce repeated global memory accesses.
- **GEMV:** Each GPU thread calculates one element of the output vector by multiplying a matrix row with the input vector and adding the products.
- **Transpose:** The basic version swaps the row and column indices. In the optimized version, we use shared memory with padding to reduce bank conflicts and improve memory access.

We copied the input data from the CPU to the GPU, executed the kernels and copied the results back. We compared the GPU results with the CPU results to check correctness. We also used Nsight Systems to study GPU execution.

## Results and Discussion

We tested our implementation on an NVIDIA Tesla T4 GPU. All 20 recorded correctness tests passed.

The following table shows the execution times from our recorded benchmark results. All times are in milliseconds.

| Operation | Precision | CPU | Basic GPU | Optimized GPU |
|---|---|---:|---:|---:|
| GEMM | FP32 | 3630.80 | 9.188 | 5.794 |
| GEMM | FP64 | 3560.13 | 20.816 | 10.321 |
| GEMV | FP32 | 25.316 | 0.7340 | - |
| GEMV | FP64 | 26.944 | 0.8750 | - |
| Transpose | FP32 | 225.416 | 1.1971 | 0.8411 |
| Transpose | FP64 | 249.394 | 2.0595 | 1.4129 |

GEMM was tested using 1024 x 1024 matrices, while GEMV and transpose used 4096 x 4096 matrices. The GPU times are average kernel execution times and do not include memory allocation or data transfers. The CPU version is a serial implementation.

We observed that the GPU versions took less execution time than the CPU versions in these tests. The optimized GEMM and transpose kernels were also faster than their basic GPU versions. GEMV has only one GPU version.

## Conclusion

Through this project, we learned how to implement linear algebra operations using CUDA, manage GPU memory and use shared memory for optimization. In the future, we can improve GEMV further and compare our implementations with cuBLAS.
