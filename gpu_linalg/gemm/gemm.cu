// gemm.cu - C[MxN] = A[MxK] * B[KxN], row-major.
// Two GPU versions: naive and shared-memory tiled. Self-contained.
// Build: nvcc -O3 -arch=sm_80 gemm.cu -o gemm        Run: ./gemm [N]   (default N = 1024)
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using std::vector;

#define TILE 16
#define CHECK(call)                                                          \
    do {                                                                     \
        cudaError_t e = (call);                                              \
        if (e != cudaSuccess) {                                              \
            printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__,             \
                   cudaGetErrorString(e));                                   \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

// ------------------------------------------------------------ CPU reference
template <typename T>
void cpu_gemm(const T* A, const T* B, T* C, int M, int N, int K) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            T s = 0;
            for (int k = 0; k < K; k++) s += A[i * K + k] * B[k * N + j];
            C[i * N + j] = s;
        }
}

// ------------------------------------------------------------ GPU kernels
// Naive: one thread computes one element of C.
template <typename T>
__global__ void gemm_naive_kernel(const T* A, const T* B, T* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        T s = 0;
        for (int k = 0; k < K; k++) s += A[row * K + k] * B[k * N + col];
        C[row * N + col] = s;
    }
}

// Tiled: each block copies TILE x TILE pieces of A and B into shared memory
// and reuses them, so far fewer reads from slow global memory.
template <typename T>
__global__ void gemm_tiled_kernel(const T* A, const T* B, T* C, int M, int N, int K) {
    __shared__ T As[TILE][TILE];
    __shared__ T Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    T s = 0;
    for (int t = 0; t < (K + TILE - 1) / TILE; t++) {
        int a_col = t * TILE + threadIdx.x;
        int b_row = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[row * K + a_col] : T(0);
        Bs[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? B[b_row * N + col] : T(0);
        __syncthreads();
        for (int k = 0; k < TILE; k++) s += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = s;
}

// Launchers (device pointers)
template <typename T>
void gpu_gemm_naive(const T* A, const T* B, T* C, int M, int N, int K) {
    dim3 block(TILE, TILE), grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    gemm_naive_kernel<T><<<grid, block>>>(A, B, C, M, N, K);
}
template <typename T>
void gpu_gemm_tiled(const T* A, const T* B, T* C, int M, int N, int K) {
    dim3 block(TILE, TILE), grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    gemm_tiled_kernel<T><<<grid, block>>>(A, B, C, M, N, K);
}

// ------------------------------------------------------------ helpers
template <typename T>
using GemmFn = void (*)(const T*, const T*, T*, int, int, int);

template <typename T>
void fill(vector<T>& v) {
    for (size_t i = 0; i < v.size(); i++) v[i] = T(rand()) / T(RAND_MAX) * 2 - 1;
}

template <typename F>
float gpu_ms(F launch, int iters = 10) {
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    launch();  // warm-up
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(a));
    for (int i = 0; i < iters; i++) launch();
    CHECK(cudaEventRecord(b));
    CHECK(cudaEventSynchronize(b));
    CHECK(cudaGetLastError());
    float ms;
    CHECK(cudaEventElapsedTime(&ms, a, b));
    return ms / iters;
}

// ------------------------------------------------------------ tests
int fails = 0;

template <typename T>
void test(const char* name, const char* prec, GemmFn<T> fn, int M, int N, int K, double tol) {
    vector<T> A(M * K), B(K * N), ref(M * N), got(M * N);
    fill(A);
    fill(B);
    cpu_gemm(A.data(), B.data(), ref.data(), M, N, K);

    T *dA, *dB, *dC;
    CHECK(cudaMalloc(&dA, A.size() * sizeof(T)));
    CHECK(cudaMalloc(&dB, B.size() * sizeof(T)));
    CHECK(cudaMalloc(&dC, got.size() * sizeof(T)));
    CHECK(cudaMemcpy(dA, A.data(), A.size() * sizeof(T), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, B.data(), B.size() * sizeof(T), cudaMemcpyHostToDevice));
    fn(dA, dB, dC, M, N, K);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(got.data(), dC, got.size() * sizeof(T), cudaMemcpyDeviceToHost));

    double err = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        double e = fabs((double)got[i] - (double)ref[i]);
        if (e != e || e > err) err = e;  // NaN sticks
    }
    bool ok = err <= tol;
    if (!ok) fails++;
    printf("[%s] %-12s %s %3dx%3dx%3d  max_err=%.2e\n", ok ? "PASS" : "FAIL", name, prec, M, N, K, err);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
}

template <typename T>
void run_tests(const char* prec, double tol) {
    test<T>("gemm_naive", prec, gpu_gemm_naive<T>, 64, 64, 64, tol);
    test<T>("gemm_naive", prec, gpu_gemm_naive<T>, 37, 53, 29, tol);
    test<T>("gemm_tiled", prec, gpu_gemm_tiled<T>, 64, 64, 64, tol);
    test<T>("gemm_tiled", prec, gpu_gemm_tiled<T>, 37, 53, 29, tol);
}

// ------------------------------------------------------------ benchmark
template <typename T>
void bench(const char* prec, int n) {
    size_t cnt = (size_t)n * n;
    vector<T> A(cnt), B(cnt), C(cnt);
    fill(A);
    fill(B);
    T *dA, *dB, *dC;
    CHECK(cudaMalloc(&dA, cnt * sizeof(T)));
    CHECK(cudaMalloc(&dB, cnt * sizeof(T)));
    CHECK(cudaMalloc(&dC, cnt * sizeof(T)));
    CHECK(cudaMemcpy(dA, A.data(), cnt * sizeof(T), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, B.data(), cnt * sizeof(T), cudaMemcpyHostToDevice));

    auto t0 = std::chrono::steady_clock::now();
    cpu_gemm(A.data(), B.data(), C.data(), n, n, n);
    double cpu = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    float naive = gpu_ms([&] { gpu_gemm_naive<T>(dA, dB, dC, n, n, n); });
    float tiled = gpu_ms([&] { gpu_gemm_tiled<T>(dA, dB, dC, n, n, n); });
    printf("%s %dx%d | CPU %9.2f ms | naive %8.3f ms (%6.1fx) | tiled %8.3f ms (%6.1fx)\n",
           prec, n, n, cpu, naive, cpu / naive, tiled, cpu / tiled);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
}

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 1024;
    int count = 0;
    CHECK(cudaGetDeviceCount(&count));
    if (count == 0) { printf("No GPU found. Run on a GPU node.\n"); return 1; }
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, 0));
    printf("GPU: %s\n\n== Tests ==\n", p.name);

    run_tests<float>("fp32", 1e-4);
    run_tests<double>("fp64", 1e-10);
    printf(fails ? "%d test(s) FAILED\n" : "All tests passed\n", fails);

    printf("\n== Timing ==\n");
    bench<float>("fp32", n);
    bench<double>("fp64", n);
    return fails ? 1 : 0;
}
