//PART-START
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_pipeline.h>

#define TILE_M 32
#define TILE_N 8
#define TILE_K 64
#define BLOCK_SIZE 512
#define PADDING_A 8
#define PADDING_B 8

using namespace nvcuda;
using namespace cooperative_groups;

__global__ void batched_matmul_kernel(const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C,
                                      int batch_size, int m, int k, int n) {
    // Dynamic shared memory layout:
    // A tile: double-buffered, 128 rows × (TILE_K + PADDING_A) halfs
    // B tile: double-buffered, TILE_K rows × (128 + PADDING_B) halfs
    extern __shared__ half smem[];
    half* As_base = smem;
    half* Bs_base = smem + 2 * 128 * (TILE_K + PADDING_A);

    thread_block block = this_thread_block();
    thread_block_tile<32> warp = tiled_partition<32>(block);

    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int warp_m = warp_id / 4;
    const int warp_n = warp_id % 4;

    const int batch = blockIdx.z;
    const int tile_m = blockIdx.y;
    const int tile_n = blockIdx.x;

    // Accumulator fragments (4 per warp for the 4 inner column tiles)
    wmma::fragment<wmma::accumulator, TILE_M, TILE_N, 16, float> frag_C[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        wmma::fill_fragment(frag_C[i], 0.0f);
    }

    const int n_tiles = k / TILE_K;
    int stage = 0;

    // First tile load (stage 0)
    {
        // A tile loading with alignment-aware uint4 copies
        int row = tid / 4;               // 0..127
        int col_start = (tid % 4) * 8;   // 0, 8, 16, 24

        const half* A_base_ptr = &A[batch * m * k + (tile_m * 128 + row) * k];
        half* A_smem = &As_base[0 * 128 * (TILE_K + PADDING_A) + row * (TILE_K + PADDING_A) + col_start];

        // First 8‑half segment
        uintptr_t addrA0 = reinterpret_cast<uintptr_t>(A_base_ptr + col_start);
        if ((addrA0 & 0xF) == 0) {
            __pipeline_memcpy_async(A_smem, reinterpret_cast<const uint4*>(A_base_ptr + col_start), sizeof(uint4));
        } else {
            __pipeline_memcpy_async(A_smem, A_base_ptr + col_start, 8);
            __pipeline_memcpy_async(A_smem + 4, A_base_ptr + col_start + 4, 8);
        }

        // Second 8‑half segment (offset by 32)
        uintptr_t addrA1 = reinterpret_cast<uintptr_t>(A_base_ptr + col_start + 32);
        if ((addrA1 & 0xF) == 0) {
            __pipeline_memcpy_async(A_smem + 32, reinterpret_cast<const uint4*>(A_base_ptr + col_start + 32), sizeof(uint4));
        } else {
            __pipeline_memcpy_async(A_smem + 32, A_base_ptr + col_start + 32, 8);
            __pipeline_memcpy_async(A_smem + 32 + 4, A_base_ptr + col_start + 32 + 4, 8);
        }

        // B tile loading (already alignment-aware)
        int b_row = tid / 16;            // 0..31 → rows 0..31 and 32..63
        int b_col_start = (tid % 16) * 8;// 0..120 step 8
        const half* B_base_ptr = &B[batch * k * n + (tile_n * 128 + b_col_start)];

        {
            half* B_smem0 = &Bs_base[0 * TILE_K * (128 + PADDING_B) + b_row * (128 + PADDING_B) + b_col_start];
            uintptr_t addr0 = reinterpret_cast<uintptr_t>(B_base_ptr + b_row * n);
            if ((addr0 & 0xF) == 0) {
                __pipeline_memcpy_async(B_smem0, reinterpret_cast<const uint4*>(B_base_ptr + b_row * n), sizeof(uint4));
            } else {
                __pipeline_memcpy_async(B_smem0, B_base_ptr + b_row * n, 8);
                __pipeline_memcpy_async(B_smem0 + 4, B_base_ptr + b_row * n + 4, 8);
            }
        }
        {
            half* B_smem1 = &Bs_base[0 * TILE_K * (128 + PADDING_B) + (b_row + 32) * (128 + PADDING_B) + b_col_start];
            uintptr_t addr1 = reinterpret_cast<uintptr_t>(B_base_ptr + (b_row + 32) * n);
            if ((addr1 & 0xF) == 0) {
                __pipeline_memcpy_async(B_smem1, reinterpret_cast<const uint4*>(B_base_ptr + (b_row + 32) * n), sizeof(uint4));
            } else {
                __pipeline_memcpy_async(B_smem1, B_base_ptr + (b_row + 32) * n, 8);
                __pipeline_memcpy_async(B_smem1 + 4, B_base_ptr + (b_row + 32) * n + 4, 8);
            }
        }

        __pipeline_commit();
        __pipeline_wait_prior(0);
        block.sync();
    }

    // Main k‑loop
    for (int t = 0; t < n_tiles; t++) {
        const int next_stage = stage ^ 1;

        // Pre‑fetch next tile (except after the last one)
        if (t < n_tiles - 1) {
            // A next tile
            int row = tid / 4;
            int col_start = (tid % 4) * 8;
            const half* A_base_ptr = &A[batch * m * k + (tile_m * 128 + row) * k + (t + 1) * TILE_K];
            half* A_smem_next = &As_base[next_stage * 128 * (TILE_K + PADDING_A) + row * (TILE_K + PADDING_A) + col_start];

            uintptr_t addrA0 = reinterpret_cast<uintptr_t>(A_base_ptr + col_start);
            if ((addrA0 & 0xF) == 0) {
                __pipeline_memcpy_async(A_smem_next, reinterpret_cast<const uint4*>(A_base_ptr + col_start), sizeof(uint4));
            } else {
                __pipeline_memcpy_async(A_smem_next, A_base_ptr + col_start, 8);
                __pipeline_memcpy_async(A_smem_next + 4, A_base_ptr + col_start + 4, 8);
            }

            uintptr_t addrA1 = reinterpret_cast<uintptr_t>(A_base_ptr + col_start + 32);
            if ((addrA1 & 0xF) == 0) {
                __pipeline_memcpy_async(A_smem_next + 32, reinterpret_cast<const uint4*>(A_base_ptr + col_start + 32), sizeof(uint4));
            } else {
                __pipeline_memcpy_async(A_smem_next + 32, A_base_ptr + col_start + 32, 8);
                __pipeline_memcpy_async(A_smem_next + 32 + 4, A_base_ptr + col_start + 32 + 4, 8);
            }

            // B next tile
            int b_row = tid / 16;
            int b_col_start = (tid % 16) * 8;
            const half* B_ptr = &B[batch * k * n + ((t + 1) * TILE_K + b_row) * n + (tile_n * 128 + b_col_start)];
            {
                half* B_smem_next0 = &Bs_base[next_stage * TILE_K * (128 + PADDING_B) + b_row * (128 + PADDING_B) + b_col_start];
                uintptr_t addr0 = reinterpret_cast<uintptr_t>(B_ptr);
                if ((addr0 & 0xF) == 0) {
                    __pipeline_memcpy_async(B_smem_next0, reinterpret_cast<const uint4*>(B_ptr), sizeof(uint4));
                } else {
                    __pipeline_memcpy_async(B_smem_next0, B_ptr, 8);
                    __pipeline_memcpy_async(B_smem_next0 + 4, B_ptr + 4, 8);
                }
            }
            {
                half* B_smem_next1 = &Bs_base[next_stage * TILE_K * (128 + PADDING_B) + (b_row + 32) * (128 + PADDING_B) + b_col_start];
                uintptr_t addr1 = reinterpret_cast<uintptr_t>(B_ptr + 32 * n);
                if ((addr1 & 0xF) == 0) {
                    __pipeline_memcpy_async(B_smem_next1, reinterpret_cast<const uint4*>(B_ptr + 32 * n), sizeof(uint4));
                } else {
                    __pipeline_memcpy_async(B_smem_next1, B_ptr + 32 * n, 8);
                    __pipeline_memcpy_async(B_smem_next1 + 4, B_ptr + 32 * n + 4, 8);
                }
            }

            __pipeline_commit();
        }

        // Process current tile using 4 inner K‑slices (TILE_K = 64 → 4 * 16)
        #pragma unroll
        for (int inner_tile = 0; inner_tile < 4; inner_tile++) {
            wmma::fragment<wmma::matrix_a, TILE_M, TILE_N, 16, half, wmma::row_major> frag_A;
            wmma::fragment<wmma::matrix_b, TILE_M, TILE_N, 16, half, wmma::row_major> frag_B[4];

            wmma::load_matrix_sync(frag_A,
                                   &As_base[stage * 128 * (TILE_K + PADDING_A) + (warp_m * TILE_M) * (TILE_K + PADDING_A) + inner_tile * 16],
                                   TILE_K + PADDING_A);

            #pragma unroll
            for (int i = 0; i < 4; i++) {
                wmma::load_matrix_sync(frag_B[i],
                                       &Bs_base[stage * TILE_K * (128 + PADDING_B) + (inner_tile * 16) * (128 + PADDING_B) + (warp_n * 32 + i * TILE_N)],
                                       128 + PADDING_B);
            }

            #pragma unroll
            for (int i = 0; i < 4; i++) {
                wmma::mma_sync(frag_C[i], frag_A, frag_B[i], frag_C[i]);
            }
        }

        // Advance to next stage
        if (t < n_tiles - 1) {
            __pipeline_wait_prior(0);
            block.sync();
            stage = next_stage;
        }
    }

    // Store results back to global memory
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int row = tile_m * 128 + warp_m * TILE_M;
        int col = tile_n * 128 + warp_n * 32 + i * TILE_N;
        wmma::store_matrix_sync(&C[batch * m * n + row * n + col], frag_C[i], n, wmma::mem_row_major);
    }
}
//PART-END

//PART-START part3
torch::Tensor batched_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.dim() == 3, "A must be 3D tensor");
    TORCH_CHECK(B.dim() == 3, "B must be 3D tensor");

    torch::Tensor A_half = A;
    torch::Tensor B_half = B;
    if (A.scalar_type() != torch::kHalf) {
        A_half = A.to(torch::kHalf);
    }
    if (B.scalar_type() != torch::kHalf) {
        B_half = B.to(torch::kHalf);
    }

    const int batch_size = A_half.size(0);
    const int m = A_half.size(1);
    const int k = A_half.size(2);
    const int n = B_half.size(2);

    auto C = torch::zeros({batch_size, m, n}, torch::dtype(torch::kFloat32).device(A.device()));

    dim3 grid(
        n / 128,
        m / 128,
        batch_size
    );
    dim3 block(BLOCK_SIZE);

    // Total dynamic shared memory needed: 2 * 128 * (64+8) + 2 * 64 * (128+8) halfs
    constexpr int A_TILE_BYTES = 2 * 128 * (TILE_K + PADDING_A) * sizeof(half);
    constexpr int B_TILE_BYTES = 2 * TILE_K   * (128 + PADDING_B) * sizeof(half);
    constexpr int SMEM_BYTES   = A_TILE_BYTES + B_TILE_BYTES;

    cudaFuncSetAttribute((const void*)batched_matmul_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         SMEM_BYTES);

    batched_matmul_kernel<<<grid, block, SMEM_BYTES>>>(
        reinterpret_cast<const half*>(A_half.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(B_half.data_ptr<at::Half>()),
        C.data_ptr<float>(),
        batch_size, m, k, n
    );

    return C;
}
//PART-END