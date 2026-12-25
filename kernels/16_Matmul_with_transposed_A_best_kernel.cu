// PART-START
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;
// PART-END

// Part 2: (the main body of the custom kernel function)
// PART-START
__global__ void __launch_bounds__(512, 2) matmul_transposed_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int K, int N) {

    // Tile dimensions – 128x128 output tile, K_TILE=32 with double buffering
    constexpr int M_TILE = 128;
    constexpr int N_TILE = 128;
    constexpr int K_TILE = 32;
    constexpr int STRIDE_A = 136;   // column‑major stride for A tile (K_TILE rows x M_TILE cols)
    constexpr int STRIDE_B = 136;   // row‑major stride for B tile

    // Double‑buffered shared memory with column‑major layout for A to eliminate WMMA bank conflicts
    __shared__ __align__(128) half As[2][K_TILE * STRIDE_A];   // K_TILE x M_TILE stored column‑major (i.e. As[k][m])
    __shared__ __align__(128) half Bs[2][K_TILE * STRIDE_B];   // K_TILE x N_TILE stored row‑major

    // 2D grid indexing – no wasted blocks, no Morton overhead
    int blockM = blockIdx.y;
    int blockN = blockIdx.x;

    // Out‑of‑bound block protection (not needed for this problem sizes, kept for safety)
    if (blockM >= (M + M_TILE - 1) / M_TILE || blockN >= (N + N_TILE - 1) / N_TILE) return;

    // Precomputed base offsets for the current block
    int a_block_offset = blockM * M_TILE;
    int b_block_offset = blockN * N_TILE;

    // Thread indexing (block: 32 x 16 = 512 threads, 16 warps)
    int tx = threadIdx.x;               // 0..31
    int warp_id = threadIdx.y;          // 0..15 (16 warps)

    // Each warp computes a 2×2 group of 16×16 tiles → 32×32 output
    // Warps are arranged in a 4×4 grid (4 rows, 4 columns) to cover 128×128 output tile
    int row_id = warp_id / 4;           // 0..3   (M offset in 16×16 blocks)
    int col_id = warp_id % 4;           // 0..3   (N offset in 16×16 blocks)

    int base_m = row_id * 2;            // M start (in 16×16 blocks)
    int base_n = col_id * 2;            // N start (in 16×16 blocks)

    // Accumulator fragments for the 2×2 tiles (16×16 each)
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
    wmma::fill_fragment(c00, 0.0f);
    wmma::fill_fragment(c01, 0.0f);
    wmma::fill_fragment(c10, 0.0f);
    wmma::fill_fragment(c11, 0.0f);

    int stage = 0;

    // Preload the first K‑tile (k=0..31) into stage 0 using float4 loads for bandwidth efficiency
    {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int k = warp_id * 2 + i;   // local K index 0..31, 2 per warp

            // --- Load A tile (128 columns × 32 K rows) into column‑major storage ---
            float4 a_val = __ldg(reinterpret_cast<const float4*>(
                &A[k * M + a_block_offset + tx * 4]));
            As[stage][ k * STRIDE_A + tx * 4 + 0 ] = __float2half(a_val.x);
            As[stage][ k * STRIDE_A + tx * 4 + 1 ] = __float2half(a_val.y);
            As[stage][ k * STRIDE_A + tx * 4 + 2 ] = __float2half(a_val.z);
            As[stage][ k * STRIDE_A + tx * 4 + 3 ] = __float2half(a_val.w);

            // --- Load B tile (32 K × 128 N) ---
            float4 b_val = __ldg(reinterpret_cast<const float4*>(
                &B[k * N + b_block_offset + tx * 4]));
            Bs[stage][ k * STRIDE_B + tx * 4 + 0 ] = __float2half(b_val.x);
            Bs[stage][ k * STRIDE_B + tx * 4 + 1 ] = __float2half(b_val.y);
            Bs[stage][ k * STRIDE_B + tx * 4 + 2 ] = __float2half(b_val.z);
            Bs[stage][ k * STRIDE_B + tx * 4 + 3 ] = __float2half(b_val.w);
        }
    }
    __syncthreads();

    // Main K‑loop with double buffering and sub‑tile processing
    #pragma unroll 1
    for (int k_tile = 0; k_tile < K; k_tile += K_TILE) {
        int next_stage = stage ^ 1;

        // ---------- Explicit software prefetch for the next K-tile ----------
        // Load the next tile's float4 elements into registers early (before compute)
        // to hide L1TEX latency behind the current tile computation.
        float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 b1 = make_float4(0.f, 0.f, 0.f, 0.f);
        
        if (k_tile + K_TILE < K) {
            int k_next = k_tile + K_TILE;
            int k0 = k_next + warp_id * 2;
            int k1 = k0 + 1;

            // Load two rows of A (from transposed A) and two rows of B
            a0 = __ldg(reinterpret_cast<const float4*>(
                &A[k0 * M + a_block_offset + tx * 4]));
            b0 = __ldg(reinterpret_cast<const float4*>(
                &B[k0 * N + b_block_offset + tx * 4]));
            a1 = __ldg(reinterpret_cast<const float4*>(
                &A[k1 * M + a_block_offset + tx * 4]));
            b1 = __ldg(reinterpret_cast<const float4*>(
                &B[k1 * N + b_block_offset + tx * 4]));
        }
        // -----------------------------------------------------------------

        // Compute using the current stage, processing K_TILE=32 in two 16‑wide sub‑tiles
        #pragma unroll
        for (int subk = 0; subk < 2; ++subk) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> a_frag0, a_frag1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;

            half* a_ptr0 = As[stage] + (subk * 16) * STRIDE_A + (base_m * 16);
            half* a_ptr1 = As[stage] + (subk * 16) * STRIDE_A + ((base_m + 1) * 16);
            wmma::load_matrix_sync(a_frag0, a_ptr0, STRIDE_A);
            wmma::load_matrix_sync(a_frag1, a_ptr1, STRIDE_A);

            half* b_ptr0 = Bs[stage] + (subk * 16) * STRIDE_B + (base_n * 16);
            wmma::load_matrix_sync(b_frag, b_ptr0, STRIDE_B);
            wmma::mma_sync(c00, a_frag0, b_frag, c00);
            wmma::mma_sync(c10, a_frag1, b_frag, c10);

            half* b_ptr1 = Bs[stage] + (subk * 16) * STRIDE_B + ((base_n + 1) * 16);
            wmma::load_matrix_sync(b_frag, b_ptr1, STRIDE_B);
            wmma::mma_sync(c01, a_frag0, b_frag, c01);
            wmma::mma_sync(c11, a_frag1, b_frag, c11);
        }

        // ---------- Write prefetched data to shared memory (next stage) ----------
        // This store is delayed until after the current tile's computation is finished,
        // hiding the load‑to‑store dependency and overlapping global memory latency.
        if (k_tile + K_TILE < K) {
            int wa = warp_id * 2;   // base k index for this warp

            // A tile: column‑major layout (As[k][m])
            As[next_stage][ wa * STRIDE_A + tx * 4 + 0 ] = __float2half(a0.x);
            As[next_stage][ wa * STRIDE_A + tx * 4 + 1 ] = __float2half(a0.y);
            As[next_stage][ wa * STRIDE_A + tx * 4 + 2 ] = __float2half(a0.z);
            As[next_stage][ wa * STRIDE_A + tx * 4 + 3 ] = __float2half(a0.w);
            As[next_stage][ (wa + 1) * STRIDE_A + tx * 4 + 0 ] = __float2half(a1.x);
            As[next_stage][ (wa + 1) * STRIDE_A + tx * 4 + 1 ] = __float2half(a1.y);
            As[next_stage][ (wa + 1) * STRIDE_A + tx * 4 + 2 ] = __float2half(a1.z);
            As[next_stage][ (wa + 1) * STRIDE_A + tx * 4 + 3 ] = __float2half(a1.w);

            // B tile: row‑major layout
            Bs[next_stage][ wa * STRIDE_B + tx * 4 + 0 ] = __float2half(b0.x);
            Bs[next_stage][ wa * STRIDE_B + tx * 4 + 1 ] = __float2half(b0.y);
            Bs[next_stage][ wa * STRIDE_B + tx * 4 + 2 ] = __float2half(b0.z);
            Bs[next_stage][ wa * STRIDE_B + tx * 4 + 3 ] = __float2half(b0.w);
            Bs[next_stage][ (wa + 1) * STRIDE_B + tx * 4 + 0 ] = __float2half(b1.x);
            Bs[next_stage][ (wa + 1) * STRIDE_B + tx * 4 + 1 ] = __float2half(b1.y);
            Bs[next_stage][ (wa + 1) * STRIDE_B + tx * 4 + 2 ] = __float2half(b1.z);
            Bs[next_stage][ (wa + 1) * STRIDE_B + tx * 4 + 3 ] = __float2half(b1.w);
        }
        // -------------------------------------------------------------------------

        __syncthreads();
        stage = next_stage;
    }

    // Store the computed 2×2 tiles back to global memory
    {
        int m_start = a_block_offset + base_m * 16;
        int n_start = b_block_offset + base_n * 16;

        float* c_ptr00 = C + m_start * N + n_start;
        float* c_ptr01 = C + m_start * N + n_start + 16;
        float* c_ptr10 = C + (m_start + 16) * N + n_start;
        float* c_ptr11 = C + (m_start + 16) * N + n_start + 16;

        wmma::store_matrix_sync(c_ptr00, c00, N, wmma::mem_row_major);
        wmma::store_matrix_sync(c_ptr01, c01, N, wmma::mem_row_major);
        wmma::store_matrix_sync(c_ptr10, c10, N, wmma::mem_row_major);
        wmma::store_matrix_sync(c_ptr11, c11, N, wmma::mem_row_major);
    }
}
// PART-END

// Part 3: (the top-level interface for encapsulating into a Torch operator)
// PART-START
torch::Tensor matmul_transposed_cuda(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.dim() == 2, "A must be 2D");
    TORCH_CHECK(B.dim() == 2, "B must be 2D");
    int K = A.size(0);
    int M = A.size(1);
    int N = B.size(1);
    TORCH_CHECK(B.size(0) == K, "A and B must have the same number of rows");

    auto C = torch::zeros({M, N}, A.options());
    
    if (M == 0 || N == 0 || K == 0) {
        return C;
    }

    // Optimized block: 32×16 = 512 threads, 16 warps matching the 128×128 tile
    dim3 block(32, 16);

    // 2D grid directly mapping to output tiles – no wasted blocks, simple indexing
    const int M_TILE = 128, N_TILE = 128;
    int gridM = (M + M_TILE - 1) / M_TILE;
    int gridN = (N + N_TILE - 1) / N_TILE;
    dim3 grid(gridN, gridM);  // x corresponds to N, y to M (matching kernel blockIdx mapping)

    matmul_transposed_kernel<<<grid, block>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
        M, K, N);

    return C;
}
// PART-END