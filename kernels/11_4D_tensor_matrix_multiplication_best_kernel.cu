#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cuda_pipeline.h>
#include <ATen/cuda/CUDAContext.h>

//PART-START
__global__ __launch_bounds__(128) void tensor_matmul_kernel(const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ out,
                                                             int M, int l, int k) {
    // Compute grid dimensions
    const int grid_x = (M + 63) / 64;
    const int grid_y = (k + 255) / 256;
    const int total_blocks = grid_x * grid_y;
    
    // Apply XOR-shuffle remapping to improve L2 cache hit rate
    const int block_id = blockIdx.x;
    const int swizzled_block_id = (total_blocks == 65536) ? 
                                 (block_id ^ (block_id >> 8)) : 
                                 block_id;
    
    // Compute tile indices
    const int row_tile = swizzled_block_id / grid_y;
    const int col_tile = swizzled_block_id % grid_y;

    __shared__ __align__(16) half smem_A[2][64][16];
    __shared__ __align__(16) half smem_B[2][16][264];
    // Per‑warp scratchpad for coalesced output (4 warps, each stores one 16×16 tile at a time)
    __shared__ __align__(16) float smem_frag[4][16][16];

    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;
    int stage = 0;

    // 4 warps: each warp covers 16 rows and the full 256 columns
    const int row_group = warp_id;

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> a_frag;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half, nvcuda::wmma::row_major> b_frag[16];
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc_frag[16];

    // Initialize accumulators
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        nvcuda::wmma::fill_fragment(acc_frag[i], 0.0f);
    }

    // Async double‑buffered loading of A and B tiles
    auto load_tile = [&](int stage_idx, int t_offset) {
        // ----- Load tile A (64x16) ------
        // 128 chunks, each thread handles one chunk (warp‑cooperative by threadIdx.x grouping)
        {
            const int chunk = threadIdx.x;   // blockDim.x == 128
            const int row = chunk / 2;
            const int col_chunk = (chunk % 2) * 8;
            const int global_idx = (row_tile * 64 + row) * l + t_offset + col_chunk;
            __pipeline_memcpy_async(&smem_A[stage_idx][row][col_chunk], &A[global_idx], 16);
        }

        // ----- Load tile B (16x256) ------
        // 512 chunks, each warp loads a contiguous block of 128 chunks
        const int warp_chunks_b = 128;               // 512 / 4 warps
        const int base_chunk_b = warp_id * warp_chunks_b;
        #pragma unroll
        for (int iter = 0; iter < warp_chunks_b / 32; ++iter) {
            const int chunk = base_chunk_b + lane_id + iter * 32;
            const int row = chunk / 32;
            const int col_chunk = (chunk % 32) * 8;
            const int global_idx = (t_offset + row) * k + col_tile * 256 + col_chunk;
            __pipeline_memcpy_async(&smem_B[stage_idx][row][col_chunk], &B[global_idx], 16);
        }
    };

    if (0 < l) {
        load_tile(0, 0);
        __pipeline_commit();
        __pipeline_wait_prior(0);
        __syncthreads();
    }

    // Main compute loop over the reduction dimension
    for (int t = 0; t < l; t += 16) {
        int current_stage = stage;
        int next_stage = 1 - stage;

        if (t + 16 < l) {
            load_tile(next_stage, t + 16);
            __pipeline_commit();
        }

        // Load one A fragment per warp (16 rows) and reuse for all B fragments
        nvcuda::wmma::load_matrix_sync(a_frag, &smem_A[current_stage][row_group * 16][0], 16);
        
        // Load 16 B fragments spanning the full 256 columns
        nvcuda::wmma::load_matrix_sync(b_frag[0],  &smem_B[current_stage][0][0],   264);
        nvcuda::wmma::load_matrix_sync(b_frag[1],  &smem_B[current_stage][0][16],  264);
        nvcuda::wmma::load_matrix_sync(b_frag[2],  &smem_B[current_stage][0][32],  264);
        nvcuda::wmma::load_matrix_sync(b_frag[3],  &smem_B[current_stage][0][48],  264);
        nvcuda::wmma::load_matrix_sync(b_frag[4],  &smem_B[current_stage][0][64],  264);
        nvcuda::wmma::load_matrix_sync(b_frag[5],  &smem_B[current_stage][0][80],  264);
        nvcuda::wmma::load_matrix_sync(b_frag[6],  &smem_B[current_stage][0][96],  264);
        nvcuda::wmma::load_matrix_sync(b_frag[7],  &smem_B[current_stage][0][112], 264);
        nvcuda::wmma::load_matrix_sync(b_frag[8],  &smem_B[current_stage][0][128], 264);
        nvcuda::wmma::load_matrix_sync(b_frag[9],  &smem_B[current_stage][0][144], 264);
        nvcuda::wmma::load_matrix_sync(b_frag[10], &smem_B[current_stage][0][160], 264);
        nvcuda::wmma::load_matrix_sync(b_frag[11], &smem_B[current_stage][0][176], 264);
        nvcuda::wmma::load_matrix_sync(b_frag[12], &smem_B[current_stage][0][192], 264);
        nvcuda::wmma::load_matrix_sync(b_frag[13], &smem_B[current_stage][0][208], 264);
        nvcuda::wmma::load_matrix_sync(b_frag[14], &smem_B[current_stage][0][224], 264);
        nvcuda::wmma::load_matrix_sync(b_frag[15], &smem_B[current_stage][0][240], 264);
        
        // Each warp performs 16 MMA operations (same A, different B columns)
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            nvcuda::wmma::mma_sync(acc_frag[m], a_frag, b_frag[m], acc_frag[m]);
        }

        if (t + 16 < l) {
            __pipeline_wait_prior(0);
            __syncthreads();
        }

        stage = next_stage;
    }

    float* out_tile = out + (row_tile * 64) * k + col_tile * 256;

    // Coalesced output: each warp writes its 16 fragments independently
    #pragma unroll
    for (int frag_idx = 0; frag_idx < 16; ++frag_idx) {
        nvcuda::wmma::store_matrix_sync(&smem_frag[warp_id][0][0], acc_frag[frag_idx], 16,
                                        nvcuda::wmma::mem_row_major);
        __syncwarp();
        {
            float* gp = out_tile + row_group * 16 * k + frag_idx * 16;
            int tid = lane_id;
            // first 8 rows
            int row = tid / 4;
            int col = (tid % 4) * 4;
            float4 val = reinterpret_cast<float4*>(&smem_frag[warp_id][row][col])[0];
            reinterpret_cast<float4*>(gp + row * k + col)[0] = val;
            // rows 8..15
            row = tid / 4 + 8;
            val = reinterpret_cast<float4*>(&smem_frag[warp_id][row][col])[0];
            reinterpret_cast<float4*>(gp + row * k + col)[0] = val;
        }
    }
}
//PART-END

//PART-START
torch::Tensor tensor_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    auto A_cont = A.contiguous();
    auto B_cont = B.contiguous();
    
    int b = A_cont.size(0);
    int i = A_cont.size(1);
    int j = A_cont.size(2);
    int l = A_cont.size(3);
    int k_size = B_cont.size(1);
    
    auto A_half = A_cont.to(torch::kFloat16);
    auto B_half = B_cont.to(torch::kFloat16);
    
    int M = b * i * j;
    auto out = torch::zeros({M, k_size}, A_cont.options().dtype(torch::kFloat));
    
    const int grid_x = (M + 63) / 64;
    const int grid_y = (k_size + 255) / 256;
    const int total_blocks = grid_x * grid_y;
    
    // Block size 128 (4 warps) for higher occupancy and reduced register pressure
    dim3 grid(total_blocks);
    dim3 block(128, 1);
    
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    tensor_matmul_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const half*>(A_half.data_ptr<torch::Half>()),
        reinterpret_cast<const half*>(B_half.data_ptr<torch::Half>()),
        out.data_ptr<float>(),
        M, l, k_size
    );
    
    return out.view({b, i, j, k_size});
}
//PART-END