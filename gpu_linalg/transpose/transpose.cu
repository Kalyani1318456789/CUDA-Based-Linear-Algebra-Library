// transpose.cu - out[NxM] = in[MxN]^T, row-major.
// Two GPU versions: naive and shared-memory (with +1 padding). Self-contained.
// Build: nvcc -O3 -arch=sm_80 transpose.cu -o transpose     Run: ./transpose [N]   (default N = 4096)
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
void cpu_transpose(const T* in, T* out, int M, int N) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) out[j * M + i] = in[i * N + j];
}

// ------------------------------------------------------------ GPU kernels
// Naive: reads are coalesced, writes are strided (slow).
template <typename T>
__global__ void transpose_naive_kernel(const T* in, T* out, int M, int N) {
    int x = blockIdx.x * TILE + threadIdx.x;  // column in input
    int y = blockIdx.y * TILE + threadIdx.y;  // row in input
    if (y < M && x < N) out[x * M + y] = in[y * N + x];
}

// Shared memory: read a tile (coalesced), then write it transposed (coalesced).
// The +1 in the tile width avoids shared-memory bank conflicts.
template <typename T>
__global__ void transpose_shared_kernel(const T* in, T* out, int M, int N) {
    __shared__ T tile[TILE][TILE + 1];
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    if (y < M && x < N) tile[threadIdx.y][threadIdx.x] = in[y * N + x];
    __syncthreads();
    int ox = blockIdx.y * TILE + threadIdx.x;  // column in output
    int oy = blockIdx.x * TILE + threadIdx.y;  // row in output
    if (oy < N && ox < M) out[oy * M + ox] = tile[threadIdx.x][threadIdx.y];
}

template <typename T>
void gpu_transpose_naive(const T* in, T* out, int M, int N) {
    dim3 block(TILE, TILE), grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    transpose_naive_kernel<T><<<grid, block>>>(in, out, M, N);
}
template <typename T>
void gpu_transpose_shared(const T* in, T* out, int M, int N) {
    dim3 block(TILE, TILE), grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    transpose_shared_kernel<T><<<grid, block>>>(in, out, M, N);
}

// ------------------------------------------------------------ helpers
template <typename T>
using TransFn = void (*)(const T*, T*, int, int);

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
void test(const char* name, const char* prec, TransFn<T> fn, int M, int N) {
    vector<T> A(M * N), ref(M * N), got(M * N);
    fill(A);
    cpu_transpose(A.data(), ref.data(), M, N);

    T *dA, *dO;
    CHECK(cudaMalloc(&dA, A.size() * sizeof(T)));
    CHECK(cudaMalloc(&dO, got.size() * sizeof(T)));
    CHECK(cudaMemcpy(dA, A.data(), A.size() * sizeof(T), cudaMemcpyHostToDevice));
    fn(dA, dO, M, N);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(got.data(), dO, got.size() * sizeof(T), cudaMemcpyDeviceToHost));

    // Transpose only moves data, so the result must match exactly.
    size_t bad = 0;
    for (size_t i = 0; i < ref.size(); i++)
        if (got[i] != ref[i]) bad++;
    if (bad) fails++;
    printf("[%s] %-18s %s %3dx%-3d  mismatches=%zu\n", bad ? "FAIL" : "PASS", name, prec, M, N, bad);
    cudaFree(dA); cudaFree(dO);
}

template <typename T>
void run_tests(const char* prec) {
    test<T>("transpose_naive", prec, gpu_transpose_naive<T>, 64, 64);
    test<T>("transpose_naive", prec, gpu_transpose_naive<T>, 45, 70);
    test<T>("transpose_shared", prec, gpu_transpose_shared<T>, 64, 64);
    test<T>("transpose_shared", prec, gpu_transpose_shared<T>, 45, 70);
}

// ------------------------------------------------------------ benchmark
template <typename T>
void bench(const char* prec, int n) {
    size_t cnt = (size_t)n * n;
    vector<T> A(cnt), O(cnt);
    fill(A);
    T *dA, *dO;
    CHECK(cudaMalloc(&dA, cnt * sizeof(T)));
    CHECK(cudaMalloc(&dO, cnt * sizeof(T)));
    CHECK(cudaMemcpy(dA, A.data(), cnt * sizeof(T), cudaMemcpyHostToDevice));

    auto t0 = std::chrono::steady_clock::now();
    cpu_transpose(A.data(), O.data(), n, n);
    double cpu = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    float naive = gpu_ms([&] { gpu_transpose_naive<T>(dA, dO, n, n); });
    float shared = gpu_ms([&] { gpu_transpose_shared<T>(dA, dO, n, n); });
    printf("%s %dx%d | CPU %8.3f ms | naive %8.4f ms (%6.1fx) | shared %8.4f ms (%6.1fx)\n",
           prec, n, n, cpu, naive, cpu / naive, shared, cpu / shared);
    cudaFree(dA); cudaFree(dO);
}

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 4096;
    int count = 0;
    CHECK(cudaGetDeviceCount(&count));
    if (count == 0) { printf("No GPU found. Run on a GPU node.\n"); return 1; }
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, 0));
    printf("GPU: %s\n\n== Tests ==\n", p.name);

    run_tests<float>("fp32");
    run_tests<double>("fp64");
    printf(fails ? "%d test(s) FAILED\n" : "All tests passed\n", fails);

    printf("\n== Timing ==\n");
    bench<float>("fp32", n);
    bench<double>("fp64", n);
    return fails ? 1 : 0;
}
