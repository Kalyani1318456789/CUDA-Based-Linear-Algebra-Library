// gemv.cu - y[M] = A[MxN] * x[N], row-major. One thread per row. Self-contained.
// Build: nvcc -O3 -arch=sm_80 gemv.cu -o gemv        Run: ./gemv [N]   (default N = 4096)
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using std::vector;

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
void cpu_gemv(const T* A, const T* x, T* y, int M, int N) {
    for (int i = 0; i < M; i++) {
        T s = 0;
        for (int j = 0; j < N; j++) s += A[i * N + j] * x[j];
        y[i] = s;
    }
}

// ------------------------------------------------------------ GPU kernel
template <typename T>
__global__ void gemv_kernel(const T* A, const T* x, T* y, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M) {
        T s = 0;
        for (int j = 0; j < N; j++) s += A[row * N + j] * x[j];
        y[row] = s;
    }
}

template <typename T>
void gpu_gemv(const T* A, const T* x, T* y, int M, int N) {
    gemv_kernel<T><<<(M + 255) / 256, 256>>>(A, x, y, M, N);
}

// ------------------------------------------------------------ helpers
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
void test(const char* prec, int M, int N, double tol) {
    vector<T> A(M * N), x(N), ref(M), got(M);
    fill(A);
    fill(x);
    cpu_gemv(A.data(), x.data(), ref.data(), M, N);

    T *dA, *dx, *dy;
    CHECK(cudaMalloc(&dA, A.size() * sizeof(T)));
    CHECK(cudaMalloc(&dx, x.size() * sizeof(T)));
    CHECK(cudaMalloc(&dy, got.size() * sizeof(T)));
    CHECK(cudaMemcpy(dA, A.data(), A.size() * sizeof(T), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dx, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
    gpu_gemv<T>(dA, dx, dy, M, N);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(got.data(), dy, got.size() * sizeof(T), cudaMemcpyDeviceToHost));

    double err = 0;
    for (int i = 0; i < M; i++) {
        double e = fabs((double)got[i] - (double)ref[i]);
        if (e != e || e > err) err = e;  // NaN sticks
    }
    bool ok = err <= tol;
    if (!ok) fails++;
    printf("[%s] gemv %s %4dx%-4d  max_err=%.2e\n", ok ? "PASS" : "FAIL", prec, M, N, err);
    cudaFree(dA); cudaFree(dx); cudaFree(dy);
}

// ------------------------------------------------------------ benchmark
template <typename T>
void bench(const char* prec, int n) {
    size_t cnt = (size_t)n * n;
    vector<T> A(cnt), x(n), y(n);
    fill(A);
    fill(x);
    T *dA, *dx, *dy;
    CHECK(cudaMalloc(&dA, cnt * sizeof(T)));
    CHECK(cudaMalloc(&dx, n * sizeof(T)));
    CHECK(cudaMalloc(&dy, n * sizeof(T)));
    CHECK(cudaMemcpy(dA, A.data(), cnt * sizeof(T), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dx, x.data(), n * sizeof(T), cudaMemcpyHostToDevice));

    auto t0 = std::chrono::steady_clock::now();
    cpu_gemv(A.data(), x.data(), y.data(), n, n);
    double cpu = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    float gpu = gpu_ms([&] { gpu_gemv<T>(dA, dx, dy, n, n); });
    printf("%s %dx%d | CPU %8.3f ms | GPU %8.4f ms | speedup %6.1fx\n", prec, n, n, cpu, gpu, cpu / gpu);
    cudaFree(dA); cudaFree(dx); cudaFree(dy);
}

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 4096;
    int count = 0;
    CHECK(cudaGetDeviceCount(&count));
    if (count == 0) { printf("No GPU found. Run on a GPU node.\n"); return 1; }
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, 0));
    printf("GPU: %s\n\n== Tests ==\n", p.name);

    test<float>("fp32", 100, 77, 1e-4);
    test<float>("fp32", 1000, 500, 1e-3);
    test<double>("fp64", 100, 77, 1e-10);
    test<double>("fp64", 1000, 500, 1e-10);
    printf(fails ? "%d test(s) FAILED\n" : "All tests passed\n", fails);

    printf("\n== Timing ==\n");
    bench<float>("fp32", n);
    bench<double>("fp64", n);
    return fails ? 1 : 0;
}
