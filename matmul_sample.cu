#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

#define DEFAULT_N 4

void cudaCheckError(cudaError_t err, const char *file, int line) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s:%d: %s\n", file, line, cudaGetErrorString(err));
        exit(1);
    }
}

#define cudaCheck(call) cudaCheckError((call), __FILE__, __LINE__)

__global__ void matmul_kernel_single(const float *A, const float *B, float *C, int width) {
    for (int i = 0; i < width; i++) {
        for (int j = 0; j < width; j++) {
            float sum = 0.0f;
            for (int k = 0; k < width; k++) {
                sum += A[i * width + k] * B[k * width + j];
            }
            C[i * width + j] = sum;
        }
    }
}

__global__ void matmul_kernel_naive(const float *A, const float *B, float *C, int width) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= width || col >= width) return;

    float sum = 0.0f;
    for (int k = 0; k < width; k++) {
        sum += A[row * width + k] * B[k * width + col];
    }
    C[row * width + col] = sum;
}

template <int TILE>
__global__ void matmul_kernel_tiled(const float *A, const float *B, float *C, int width) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    float sum = 0.0f;
    int numTiles = (width + TILE - 1) / TILE;
    for (int t = 0; t < numTiles; t++) {
        int aCol = t * TILE + tx;
        int bRow = t * TILE + ty;
        As[ty][tx] = (row < width && aCol < width) ? A[row * width + aCol] : 0.0f;
        Bs[ty][tx] = (bRow < width && col < width) ? B[bRow * width + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; k++) {
            sum += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    if (row < width && col < width) C[row * width + col] = sum;
}

int main(int argc, char**argv) {
    int N = DEFAULT_N;
    const char *mode = "naive";
    int tile = 16;

    if (argc < 2 || argc > 4) {
        fprintf(stderr, "Usage: %s <N> [single|naive|tiled] [tile=8|16|32]\n", argv[0]);
        return 1;
    }
    N = atoi(argv[1]);
    if (N <= 0) {
        fprintf(stderr, "Matrix size must be a positive integer.\n");
        return 1;
    }
    if (argc >= 3) mode = argv[2];
    if (argc >= 4) tile = atoi(argv[3]);

    size_t bytes = (size_t)N * N * sizeof(float);

    float *h_A = (float *)malloc(bytes);
    float *h_B = (float *)malloc(bytes);
    float *h_C = (float *)malloc(bytes);

    for (int i = 0; i < N * N; i++) {
        h_A[i] = (float)(i + 1);
        h_B[i] = 1.0f;
    }

    float *d_A, *d_B, *d_C;
    cudaCheck(cudaMalloc((void **)&d_A, bytes));
    cudaCheck(cudaMalloc((void **)&d_B, bytes));
    cudaCheck(cudaMalloc((void **)&d_C, bytes));

    cudaCheck(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    float elapsed_ms;
    cudaCheck(cudaEventCreate(&start));
    cudaCheck(cudaEventCreate(&stop));

    cudaCheck(cudaEventRecord(start));

    if (strcmp(mode, "single") == 0) {
        matmul_kernel_single<<<1, 1>>>(d_A, d_B, d_C, N);
    } else if (strcmp(mode, "naive") == 0) {
        dim3 block(16, 16);
        dim3 grid((N + 15) / 16, (N + 15) / 16);
        matmul_kernel_naive<<<grid, block>>>(d_A, d_B, d_C, N);
    } else if (strcmp(mode, "tiled") == 0) {
        dim3 block(tile, tile);
        dim3 grid((N + tile - 1) / tile, (N + tile - 1) / tile);
        if (tile == 8)       matmul_kernel_tiled<8> <<<grid, block>>>(d_A, d_B, d_C, N);
        else if (tile == 16) matmul_kernel_tiled<16><<<grid, block>>>(d_A, d_B, d_C, N);
        else if (tile == 32) matmul_kernel_tiled<32><<<grid, block>>>(d_A, d_B, d_C, N);
        else {
            fprintf(stderr, "tile must be 8, 16, or 32\n");
            return 1;
        }
    } else {
        fprintf(stderr, "Unknown mode: %s\n", mode);
        return 1;
    }

    cudaCheck(cudaGetLastError());
    cudaCheck(cudaEventRecord(stop));
    cudaCheck(cudaEventSynchronize(stop));
    cudaCheck(cudaEventElapsedTime(&elapsed_ms, start, stop));

    cudaCheck(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));
    printf("N=%d mode=%s tile=%d time=%.3f ms\n",
           N, mode, (strcmp(mode, "tiled") == 0) ? tile : 0, elapsed_ms);

    cudaCheck(cudaFree(d_A));
    cudaCheck(cudaFree(d_B));
    cudaCheck(cudaFree(d_C));
    cudaCheck(cudaEventDestroy(start));
    cudaCheck(cudaEventDestroy(stop));

    free(h_A);
    free(h_B);
    free(h_C);

    return 0;
}
