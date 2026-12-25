// PART-START
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_fp16.h>
#include <cuda/std/cstdint>

#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16
#define K_TILE 32  // Process 32 elements along the K‑dimension per tile (halves the outer loop count)
#define BLOCK_ROW_WARPS 4
#define BLOCK_COL_WARPS 2   // each warp covers two 32x32 sub‑tiles column‑wise
#define BLOCK_WARPS (BLOCK_ROW_WARPS * BLOCK_COL_WARPS) // 8
#define THREADS_PER_BLOCK (BLOCK_WARPS * 32)  // 256
// PART-END

// PART-START
__global__ void symmetric_matmul_kernel(const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C, int N) {
    // Shared memory with padding – enlarged K dimension (32 rows)
    __shared__ __align__(16) half sA[2][K_TILE][136];
    __shared__ __align__(16) half sB[2][K_TILE][136];

    const int tid = threadIdx.x + threadIdx.y * blockDim.x;       // 0..255
    const int warp_i = threadIdx.y / BLOCK_COL_WARPS;             // 0..3  (row index)
    const int warp_j = threadIdx.y % BLOCK_COL_WARPS;             // 0..1  (column index)

    // A fragments are loaded column‑major because the A tile is interpreted as transposed
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, nvcuda::wmma::col_major> a_frags[2];
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, nvcuda::wmma::row_major> b_frags[2];
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> accum_frags[2][4];

    // Initialise all accumulators
    for (int jj = 0; jj < 2; ++jj) {
        for (int i = 0; i < 4; ++i) {
            nvcuda::wmma::fill_fragment(accum_frags[jj][i], 0.0f);
        }
    }

    const int block_row = blockIdx.y * 128;
    const int block_col = blockIdx.x * 128;
    const int num_tiles = N / K_TILE;

    int buf_idx = 0;

    // ----- Preload first tile (K = 0) -----
    // Each thread loads two rows of 16 bytes for A and two rows for B
    {
        #pragma unroll
        for (int load = 0; load < 2; ++load) {
            int row = load * 16 + tid / 16;           // 0..15, then 16..31
            int col = (tid % 16) * 8;                 // 0,8,...,120
            const half* global_A = A + row * N + block_row + col;
            const half* global_B = B + row * N + block_col + col;
            half* smem_A = &sA[buf_idx][row][col];
            half* smem_B = &sB[buf_idx][row][col];
            uint32_t smem_addr_A = __cvta_generic_to_shared(smem_A);
            uint32_t smem_addr_B = __cvta_generic_to_shared(smem_B);
            uint64_t gm_addr_A = reinterpret_cast<uint64_t>(global_A);
            uint64_t gm_addr_B = reinterpret_cast<uint64_t>(global_B);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_addr_A), "l"(gm_addr_A));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_addr_B), "l"(gm_addr_B));
        }
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group %0;" :: "n"(0));
    __syncthreads();

    // ----- Main K‑tile loop with double buffering -----
    for (int t = 0; t < num_tiles; ++t) {
        int next_buf = 1 - buf_idx;

        // Prefetch next tile (except after the last one)
        if (t < num_tiles - 1) {
            const int tile_k_next = (t + 1) * K_TILE;
            #pragma unroll
            for (int load = 0; load < 2; ++load) {
                int row = load * 16 + tid / 16;
                int col = (tid % 16) * 8;
                const half* global_A = A + (tile_k_next + row) * N + block_row + col;
                const half* global_B = B + (tile_k_next + row) * N + block_col + col;
                half* smem_A = &sA[next_buf][row][col];
                half* smem_B = &sB[next_buf][row][col];
                uint32_t smem_addr_A = __cvta_generic_to_shared(smem_A);
                uint32_t smem_addr_B = __cvta_generic_to_shared(smem_B);
                uint64_t gm_addr_A = reinterpret_cast<uint64_t>(global_A);
                uint64_t gm_addr_B = reinterpret_cast<uint64_t>(global_B);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_addr_A), "l"(gm_addr_A));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_addr_B), "l"(gm_addr_B));
            }
            asm volatile("cp.async.commit_group;");
        }

        // ----- Compute on current tile -----
        // Process the two 16‑row slices of the 32‑row K tile sequentially
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            // Load A fragments (reused for both column sub‑tiles of this warp)
            nvcuda::wmma::load_matrix_sync(a_frags[0], &sA[buf_idx][kk * 16][warp_i * 32],     136);
            nvcuda::wmma::load_matrix_sync(a_frags[1], &sA[buf_idx][kk * 16][warp_i * 32 + 16], 136);

            // Loop over the two column sub‑tiles assigned to this warp
            #pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int b_col = (warp_j + jj * 2) * 32;          // 0/32/64/96
                nvcuda::wmma::load_matrix_sync(b_frags[0], &sB[buf_idx][kk * 16][b_col],     136);
                nvcuda::wmma::load_matrix_sync(b_frags[1], &sB[buf_idx][kk * 16][b_col + 16], 136);

                nvcuda::wmma::mma_sync(accum_frags[jj][0], a_frags[0], b_frags[0], accum_frags[jj][0]);
                nvcuda::wmma::mma_sync(accum_frags[jj][1], a_frags[0], b_frags[1], accum_frags[jj][1]);
                nvcuda::wmma::mma_sync(accum_frags[jj][2], a_frags[1], b_frags[0], accum_frags[jj][2]);
                nvcuda::wmma::mma_sync(accum_frags[jj][3], a_frags[1], b_frags[1], accum_frags[jj][3]);
            }
        }

        // Wait for next tile prefetch and swap buffers
        if (t < num_tiles - 1) {
            asm volatile("cp.async.wait_group %0;" :: "n"(0));
            __syncthreads();
            buf_idx = next_buf;
        }
    }

    // ----- Store results to global memory -----
    for (int jj = 0; jj < 2; ++jj) {
        const int row_offset = warp_i * 32;
        const int col_offset = (warp_j + jj * 2) * 32;
        for (int i = 0; i < 4; ++i) {
            int r = (i < 2) ? 0 : 16;
            int c = (i % 2) ? 16 : 0;
            float* c_ptr = &C[(block_row + row_offset + r) * N + (block_col + col_offset + c)];
            nvcuda::wmma::store_matrix_sync(c_ptr, accum_frags[jj][i], N, nvcuda::wmma::mem_row_major);
        }
    }
}
// PART-END

// PART-START
torch::Tensor symmetric_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto C = torch::zeros({N, N}, A.options());
    auto A_half = A.to(torch::kHalf);
    auto B_half = B.to(torch::kHalf);

    dim3 gridDim((N + 127) / 128, (N + 127) / 128);
    dim3 blockDim(32, BLOCK_WARPS);  // 32 x 8 = 256 threads

    symmetric_matmul_kernel<<<gridDim, blockDim>>>(
        reinterpret_cast<const half*>(A_half.data_ptr<torch::Half>()),
        reinterpret_cast<const half*>(B_half.data_ptr<torch::Half>()),
        C.data_ptr<float>(),
        N
    );

    return C;
}
// PART-END