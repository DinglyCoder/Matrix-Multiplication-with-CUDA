#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

// Tile size used by the tiled kernel
#define TILE_WIDTH 16

void cudaCheckError(cudaError_t err, const char *file, int line) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s:%d: %s\n",
                file, line, cudaGetErrorString(err));
        exit(1);
    }
}
#define cudaCheck(call) cudaCheckError((call), __FILE__, __LINE__)


// Task 1: single-threaded matrix multiplication. Launched with <<<1, 1>>>.
__global__ void matmul_kernel_single(const float *A, const float *B,
                                     float *C, int N) {
    for (int row = 0; row < N; row++) {
        for (int col = 0; col < N; col++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++) {
                sum += A[row * N + k] * B[k * N + col];
            }
            C[row * N + col] = sum;
        }
    }
}


// Task 2: naive parallel MM. Each thread computes one element of C.
__global__ void matmul_kernel_naive(const float *A, const float *B,
                                    float *C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Some threads may fall outside the matrix when N is not a multiple
    // of the block size.
    if (row >= N || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; k++) {
        sum += A[row * N + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}


// Task 3: tiled MM using shared memory
__global__ void matmul_kernel_tiled(const float *A, const float *B,
                                    float *C, int N) {
    // Shared memory tiles, visible to all threads in the block.
    __shared__ float As[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Bs[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x;  int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y;

    // Row and column of the C element this thread will compute.
    int Row = by * TILE_WIDTH + ty;
    int Col = bx * TILE_WIDTH + tx;

    float Cvalue = 0.0f;

    // Walk through the K dimension in TILE_WIDTH-sized chunks.
    int numTiles = (N + TILE_WIDTH - 1) / TILE_WIDTH;

    for (int m = 0; m < numTiles; m++) {
        // Each thread loads exactly one element of the A tile and one of
        // the B tile. Pad with zeros for elements outside the matrix.
        int aCol = m * TILE_WIDTH + tx;
        int bRow = m * TILE_WIDTH + ty;

        if (Row < N && aCol < N)
            As[ty][tx] = A[Row * N + aCol];
        else
            As[ty][tx] = 0.0f;

        if (bRow < N && Col < N)
            Bs[ty][tx] = B[bRow * N + Col];
        else
            Bs[ty][tx] = 0.0f;

        __syncthreads();

        // Multiply the two tiles and accumulate into Cvalue.
        for (int k = 0; k < TILE_WIDTH; k++) {
            Cvalue += As[ty][k] * Bs[k][tx];
        }

        // Wait again before the next iteration overwrites the tiles.
        __syncthreads();
    }

    if (Row < N && Col < N) {
        C[Row * N + Col] = Cvalue;
    }
}


int main(int argc, char **argv) {
    int N = 100;
    const char *mode = "naive";

    if (argc < 2 || argc > 3) {
        fprintf(stderr, "Usage: %s <N> [single|naive|tiled]\n", argv[0]);
        return 1;
    }
    N = atoi(argv[1]);
    if (N <= 0) {
        fprintf(stderr, "Matrix size must be a positive integer.\n");
        return 1;
    }
    if (argc >= 3) mode = argv[2];

    size_t bytes = (size_t)N * N * sizeof(float);

    // Allocate the matrices on the CPU and fill A and B with test values.
    float *h_A = (float *)malloc(bytes);
    float *h_B = (float *)malloc(bytes);
    float *h_C = (float *)malloc(bytes);
    for (int i = 0; i < N * N; i++) {
        h_A[i] = (float)(i + 1);
        h_B[i] = 1.0f;
    }

    // Allocate the matrices on the GPU and copy A and B over.
    float *d_A, *d_B, *d_C;
    cudaCheck(cudaMalloc((void **)&d_A, bytes));
    cudaCheck(cudaMalloc((void **)&d_B, bytes));
    cudaCheck(cudaMalloc((void **)&d_C, bytes));
    cudaCheck(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    // Use CUDA events to time only the kernel (not the H<->D copies).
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
        dim3 block(TILE_WIDTH, TILE_WIDTH);
        dim3 grid((N + TILE_WIDTH - 1) / TILE_WIDTH,
                  (N + TILE_WIDTH - 1) / TILE_WIDTH);
        matmul_kernel_tiled<<<grid, block>>>(d_A, d_B, d_C, N);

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
           N, mode,
           (strcmp(mode, "tiled") == 0) ? TILE_WIDTH : 0,
           elapsed_ms);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    free(h_A);
    free(h_B);
    free(h_C);

    return 0;
}
