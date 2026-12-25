// PART-START
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>
// PART-END

// PART-START
__global__ void gemm_kernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ out, 
                            int M, int N, int K) {
    using namespace nvcuda;
    constexpr int BLOCK_SIZE   = 64;
    constexpr int TILE_SIZE    = 16;
    constexpr int PADDED_STRIDE = 72;          // padded to avoid shared memory bank conflicts
    constexpr int WARPS_PER_BLOCK = 16;        // 512 threads / 32 = 16 warps

    // Shared memory layout: sA[BLOCK_SIZE][PADDED_STRIDE], sB[BLOCK_SIZE][PADDED_STRIDE]
    extern __shared__ char shared_mem[];
    half* sA = reinterpret_cast<half*>(shared_mem);
    half* sB = reinterpret_cast<half*>(shared_mem + BLOCK_SIZE * PADDED_STRIDE * sizeof(half));

    int tid = threadIdx.x;                     // 1D block of 512 threads
    // Each thread loads a 2x4 tile of A (2 rows, 4 columns) -> 8 halfs
    int row_in_block = (tid / 16) * 2;         // 0,2,4,...,62
    int col_in_block = (tid % 16) * 4;         // 0,4,8,...,60

    // ----- Load A tile (convert FP32 -> FP16), padded stride -----
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int row = blockIdx.y * BLOCK_SIZE + row_in_block + i;
        int col = col_in_block;
        // Use read-only cache for global loads
        float4 vec = __ldg(reinterpret_cast<const float4*>(&A[row * K + col]));
        half2* half_vec = reinterpret_cast<half2*>(&sA[(row_in_block + i) * PADDED_STRIDE + col_in_block]);
        half_vec[0] = __float22half2_rn(float2{vec.x, vec.y});
        half_vec[1] = __float22half2_rn(float2{vec.z, vec.w});
    }

    // ----- Load B tile (convert FP32 -> FP16), padded stride -----
    // Optimized store: pack four halfs into a single 64-bit store to eliminate bank conflicts
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int row = row_in_block + i;             // K dimension (0..63)
        int col = blockIdx.x * BLOCK_SIZE + col_in_block;
        float4 vec = __ldg(reinterpret_cast<const float4*>(&B[row * N + col]));
        half2 h0 = __float22half2_rn(float2{vec.x, vec.y});
        half2 h1 = __float22half2_rn(float2{vec.z, vec.w});
        uint32_t u0 = *reinterpret_cast<uint32_t*>(&h0);
        uint32_t u1 = *reinterpret_cast<uint32_t*>(&h1);
        uint64_t packed = (static_cast<uint64_t>(u1) << 32) | u0;
        *reinterpret_cast<uint64_t*>(&sB[row * PADDED_STRIDE + col_in_block]) = packed;
    }

    __syncthreads();

    // ----- WMMA computation: each warp computes a 16x16 output tile -----
    int warp_id = threadIdx.x / warpSize;                       // 0..15
    int tile_row = (warp_id / 4) * TILE_SIZE;                   // 0,16,32,48
    int tile_col = (warp_id % 4) * TILE_SIZE;                   // 0,16,32,48

    wmma::fragment<wmma::matrix_a, TILE_SIZE, TILE_SIZE, TILE_SIZE, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, TILE_SIZE, TILE_SIZE, TILE_SIZE, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, TILE_SIZE, TILE_SIZE, TILE_SIZE, float> c_frag;

    wmma::fill_fragment(c_frag, 0.0f);

    // Accumulation loop over the K dimension (single tile when K == BLOCK_SIZE)
    #pragma unroll
    for (int k_step = 0; k_step < BLOCK_SIZE; k_step += TILE_SIZE) {
        wmma::load_matrix_sync(a_frag, &sA[tile_row * PADDED_STRIDE + k_step], PADDED_STRIDE);
        wmma::load_matrix_sync(b_frag, &sB[k_step * PADDED_STRIDE + tile_col], PADDED_STRIDE);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    // ----- Store result tile directly to global memory -----
    int global_row = blockIdx.y * BLOCK_SIZE + tile_row;
    int global_col = blockIdx.x * BLOCK_SIZE + tile_col;
    wmma::store_matrix_sync(&out[global_row * N + global_col], c_frag, N, wmma::mem_row_major);
}
// PART-END

// PART-START
torch::Tensor gemm_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto out = torch::zeros({M, N}, A.options());

    constexpr int BLOCK_SIZE   = 64;
    constexpr int PADDED_STRIDE = 72;

    // 512 threads per block -> 16 warps, higher occupancy on A100
    const dim3 block(512);
    // Grid dimensions (assumes M,N are multiples of 64)
    const dim3 grid(N / BLOCK_SIZE, M / BLOCK_SIZE);

    // Shared memory: sA[64][72] and sB[64][72] in half precision
    int shared_mem_size = 2 * BLOCK_SIZE * PADDED_STRIDE * sizeof(half);

    gemm_kernel<<<grid, block, shared_mem_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        out.data_ptr<float>(),
        M, N, K
    );

    return out;
}
// PART-END