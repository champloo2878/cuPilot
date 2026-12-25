// Part 1: (top-level header files and preprocessing functions)
// PART-START
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <mma.h>

#define BLOCK_M 64
#define BLOCK_N 64
#define BLOCK_K 8
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 8
#define WARP_M 32
#define WARP_N 32
#define WARPS_M (BLOCK_M / WARP_M)
#define WARPS_N (BLOCK_N / WARP_N)

template<const int kColStride = 16, const int kStep = 8>
static __device__ __forceinline__ int swizzle_permuted_j(int i, int j) {
    static_assert(kColStride <= 16, "kColStride must <= 16");
    static_assert(kStep == 4 || kStep == 8, "kStep must be 8 or 4.");
    static_assert(kColStride % kStep == 0, "kColStride must be multiple of kStep.");
    if (kStep == 8) {
        return (((j >> 3) ^ (i >> 2)) % (kColStride >> 3)) << 3;
    } else {
        return (((j >> 2) ^ (i >> 2)) % (kColStride >> 2)) << 2;
    }
}

static __device__ __forceinline__ int swizzle_permuted_A_j(int i, int j) {
    return swizzle_permuted_j<BLOCK_K, 8>(i, j);
}
// PART-END

// Part 2: (the main body of the custom kernel function)
// PART-START
__global__ void matmul_kernel(const float* __restrict__ A, 
                              const float* __restrict__ B, 
                              float* __restrict__ out, 
                              int M, int K, int N) {
    // Double buffered shared memory with col-major layout for B
    __shared__ float sA[2][BLOCK_M][BLOCK_K];
    __shared__ float sB[2][(BLOCK_K+1) * BLOCK_N];  // Col-major with padding
    
    // WMMA fragments for four 16x16 sub-tiles
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, nvcuda::wmma::precision::tf32, nvcuda::wmma::row_major> frag_a_top, frag_a_bot;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, nvcuda::wmma::precision::tf32, nvcuda::wmma::col_major> frag_b_left, frag_b_right;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> frag_c_00, frag_c_01, frag_c_10, frag_c_11;
    
    // 1D linear thread id
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    
    // Warp mapping to 32x32 tiles: 2 warps in M, 2 warps in N
    int warp_tile_i = warp_id / WARPS_N;  // 0 or 1
    int warp_tile_j = warp_id % WARPS_N;  // 0 or 1
    
    // Swizzle for bank conflict reduction (adjusted for reduced warps)
    warp_tile_j = (warp_tile_j ^ (warp_tile_i % (BLOCK_N / WMMA_N))) % WARPS_N;
    
    // Global offset of this block
    int tile_m = blockIdx.y * BLOCK_M;
    int tile_n = blockIdx.x * BLOCK_N;
    
    // Initialize accumulators
    nvcuda::wmma::fill_fragment(frag_c_00, 0.0f);
    nvcuda::wmma::fill_fragment(frag_c_01, 0.0f);
    nvcuda::wmma::fill_fragment(frag_c_10, 0.0f);
    nvcuda::wmma::fill_fragment(frag_c_11, 0.0f);
    
    // Double buffering indices
    int buf_idx = 0;
    int next_buf = 1;
    
    // ----- Pre-load first tiles -----
    // A: each thread loads 4 elements (512/128 = 4)
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int lin = (tid * 4 + i) % (BLOCK_M * BLOCK_K);
        int a_row = lin / BLOCK_K;
        int a_col = lin % BLOCK_K;
        int global_row = tile_m + a_row;
        int global_col = a_col;
        if (global_row < M && global_col < K)
            sA[buf_idx][a_row][a_col] = A[global_row * K + global_col];
        else
            sA[buf_idx][a_row][a_col] = 0.0f;
    }
    
    // B: each thread loads 4 elements (512/128 = 4)
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int lin = (tid * 4 + i) % (BLOCK_K * BLOCK_N);
        int b_row = lin % BLOCK_K;
        int b_col = lin / BLOCK_K;
        int global_row = b_row;
        int global_col = tile_n + b_col;
        int sB_index = b_row + b_col * (BLOCK_K+1);
        if (global_row < K && global_col < N)
            sB[buf_idx][sB_index] = B[global_row * N + global_col];
        else
            sB[buf_idx][sB_index] = 0.0f;
    }
    __syncthreads();
    
    // ----- Main computation loop -----
    for (int k_step = BLOCK_K; k_step < K; k_step += BLOCK_K) {
        // Prefetch next A tile
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int lin = (tid * 4 + i) % (BLOCK_M * BLOCK_K);
            int a_row = lin / BLOCK_K;
            int a_col = lin % BLOCK_K + k_step;
            int global_row = tile_m + a_row;
            if (global_row < M && a_col < K)
                sA[next_buf][a_row][lin % BLOCK_K] = A[global_row * K + a_col];
            else
                sA[next_buf][a_row][lin % BLOCK_K] = 0.0f;
        }
        
        // Prefetch next B tile
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int lin = (tid * 4 + i) % (BLOCK_K * BLOCK_N);
            int b_row = lin % BLOCK_K + k_step;
            int b_col = lin / BLOCK_K;
            int global_col = tile_n + b_col;
            int sB_index = (lin % BLOCK_K) + (b_col) * (BLOCK_K+1);
            if (b_row < K && global_col < N)
                sB[next_buf][sB_index] = B[b_row * N + global_col];
            else
                sB[next_buf][sB_index] = 0.0f;
        }
        
        // Tensor Core operations on current tile: 2x2 grid of 16x16
        nvcuda::wmma::load_matrix_sync(frag_a_top, &sA[buf_idx][warp_tile_i * WARP_M][0], BLOCK_K);
        nvcuda::wmma::load_matrix_sync(frag_a_bot, &sA[buf_idx][warp_tile_i * WARP_M + WMMA_M][0], BLOCK_K);
        
        nvcuda::wmma::load_matrix_sync(frag_b_left, &sB[buf_idx][warp_tile_j * WARP_N * (BLOCK_K+1)], BLOCK_K+1);
        nvcuda::wmma::load_matrix_sync(frag_b_right, &sB[buf_idx][(warp_tile_j * WARP_N + WMMA_N) * (BLOCK_K+1)], BLOCK_K+1);
        
        nvcuda::wmma::mma_sync(frag_c_00, frag_a_top, frag_b_left, frag_c_00);
        nvcuda::wmma::mma_sync(frag_c_01, frag_a_top, frag_b_right, frag_c_01);
        nvcuda::wmma::mma_sync(frag_c_10, frag_a_bot, frag_b_left, frag_c_10);
        nvcuda::wmma::mma_sync(frag_c_11, frag_a_bot, frag_b_right, frag_c_11);
        
        __syncthreads();
        buf_idx = 1 - buf_idx;
        next_buf = 1 - next_buf;
    }
    
    // Process the final (or only) tile
    nvcuda::wmma::load_matrix_sync(frag_a_top, &sA[buf_idx][warp_tile_i * WARP_M][0], BLOCK_K);
    nvcuda::wmma::load_matrix_sync(frag_a_bot, &sA[buf_idx][warp_tile_i * WARP_M + WMMA_M][0], BLOCK_K);
    
    nvcuda::wmma::load_matrix_sync(frag_b_left, &sB[buf_idx][warp_tile_j * WARP_N * (BLOCK_K+1)], BLOCK_K+1);
    nvcuda::wmma::load_matrix_sync(frag_b_right, &sB[buf_idx][(warp_tile_j * WARP_N + WMMA_N) * (BLOCK_K+1)], BLOCK_K+1);
    
    nvcuda::wmma::mma_sync(frag_c_00, frag_a_top, frag_b_left, frag_c_00);
    nvcuda::wmma::mma_sync(frag_c_01, frag_a_top, frag_b_right, frag_c_01);
    nvcuda::wmma::mma_sync(frag_c_10, frag_a_bot, frag_b_left, frag_c_10);
    nvcuda::wmma::mma_sync(frag_c_11, frag_a_bot, frag_b_right, frag_c_11);
    
    // Store outputs to shared memory
    __shared__ float sC[BLOCK_M][BLOCK_N];
    nvcuda::wmma::store_matrix_sync(&sC[warp_tile_i * WARP_M][warp_tile_j * WARP_N], frag_c_00, BLOCK_N, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[warp_tile_i * WARP_M][warp_tile_j * WARP_N + WMMA_N], frag_c_01, BLOCK_N, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[warp_tile_i * WARP_M + WMMA_M][warp_tile_j * WARP_N], frag_c_10, BLOCK_N, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[warp_tile_i * WARP_M + WMMA_M][warp_tile_j * WARP_N + WMMA_N], frag_c_11, BLOCK_N, nvcuda::wmma::mem_row_major);
    
    __syncthreads();
    
    // Write back to global memory (each thread writes a patch)
    const int ROWS_PER_THREAD = BLOCK_M / blockDim.y;
    const int COLS_PER_THREAD = BLOCK_N / blockDim.x;
    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; i++) {
        #pragma unroll
        for (int j = 0; j < COLS_PER_THREAD; j++) {
            int row_in_sC = threadIdx.y * ROWS_PER_THREAD + i;
            int col_in_sC = threadIdx.x * COLS_PER_THREAD + j;
            int global_row = tile_m + row_in_sC;
            int global_col = tile_n + col_in_sC;
            if (global_row < M && global_col < N) {
                out[global_row * N + global_col] = sC[row_in_sC][col_in_sC];
            }
        }
    }
}
// PART-END

// Part 3: (the top-level interface for encapsulating into a Torch operator)
// PART-START
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    
    auto out = torch::zeros({M, N}, A.options());
    
    dim3 block(32, 4);  // 128 threads
    dim3 grid((N + BLOCK_N - 1) / BLOCK_N, (M + BLOCK_M - 1) / BLOCK_M);
    
    matmul_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), out.data_ptr<float>(), M, K, N);
    
    return out;
}
// PART-END