// PART-START
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <vector_types.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>

__inline__ __device__ float warpReduceMax(float val) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask, 32));
    return val;
}

__inline__ __device__ float warpReduceSum(float val) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        val += __shfl_xor_sync(0xffffffff, val, mask, 32);
    return val;
}

// Helper: issue asynchronous copy of a single 16‑byte float4 element
__device__ __forceinline__ void async_ldg_float4(float* smem_dst, const float* global_src) {
    unsigned smem_addr = __cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" 
                 :: "r"(smem_addr), "l"((const void*)global_src));
}
// PART-END

// PART-START
__global__ void log_softmax_kernel(
    const float* __restrict__ input, 
    float* __restrict__ output, 
    int num_rows, 
    int row_size
) {
    extern __shared__ float smem[];
    const int num_warps = 16;                  // blockDim.x / 32 = 512 / 32
    const int tile_size = 4096;                // 4k floats per tile
    const int num_tiles = (row_size + tile_size - 1) / tile_size;
    const int chunk_size = blockDim.x * 4;     // 512 * 4 = 2048

    // Shared memory layout
    float* warp_max       = smem;                          // 16 floats
    float* warp_sum       = &smem[num_warps];              // 16 floats
    float* block_tile_max = &smem[2 * num_warps];          //  1 float
    float* block_tile_sum = block_tile_max + 1;            //  1 float
    float* global_max     = block_tile_sum + 1;            //  1 float
    float* global_sum     = global_max + 1;                //  1 float
    float* buffer0        = global_sum + 1;                // first tile buffer (4096 floats)
    float* buffer1        = buffer0 + tile_size;           // second tile buffer (4096 floats)
    float* tile_results   = buffer1 + tile_size;           // 2 * num_tiles floats (max,sum per tile)

    int row     = blockIdx.x;
    int tid     = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    // Initialize global row max and sum (done only by thread 0)
    if (tid == 0) {
        *global_max = -INFINITY;
        *global_sum = 0.0f;
    }

    // Double‑buffering pointers, initially load into buffer0
    float* current_buffer = buffer0;
    float* next_buffer    = buffer1;

    // ===== First pass: compute row max and sum =====

    // ----- Prologue: load tile 0 into current_buffer using cp.async -----
    {
        int tile_start = 0;
        int load_size = min(tile_size, row_size);
        for (int sub = 0; sub < 2; sub++) {
            int base = tid * 4 + sub * chunk_size;
            if (base < load_size) {
                async_ldg_float4(&current_buffer[base], input + row * row_size + tile_start + base);
            }
        }
    }
    __syncthreads();                        // all cp.async issued
    asm volatile("cp.async.commit_group;"); // seal the group
    asm volatile("cp.async.wait_group 0;"); // wait for tile0 to finish
    __syncthreads();                        // ensure all threads see the data

    // ----- Process all tiles: fused max/sum pass -----
    for (int tile = 0; tile < num_tiles; tile++) {
        int tile_start = tile * tile_size;
        int tile_end   = min((tile + 1) * tile_size, row_size);
        int current_tile_size = tile_end - tile_start;

        // Pre‑fetch next tile into next_buffer (if not the last one) using cp.async
        if (tile < num_tiles - 1) {
            int next_tile_start = (tile + 1) * tile_size;
            int next_tile_size  = min(tile_size, row_size - next_tile_start);
            for (int sub = 0; sub < 2; sub++) {
                int base = tid * 4 + sub * chunk_size;
                if (base < next_tile_size) {
                    async_ldg_float4(&next_buffer[base], input + row * row_size + next_tile_start + base);
                }
            }
        }
        __syncthreads();                        // all cp.async issued
        asm volatile("cp.async.commit_group;"); // group the loads (possibly empty for last tile)
        // No wait here – let the copy happen in background while we process the current tile

        // Per-thread online max/sum on this tile's elements (8 elements in two chunks of 4)
        float thread_max = -INFINITY;
        float thread_sum = 0.0f;

        for (int sub = 0; sub < 2; sub++) {
            int base = tid * 4 + sub * chunk_size;
            if (base < current_tile_size) {
                float v0 = current_buffer[base    ];
                float v1 = current_buffer[base + 1];
                float v2 = current_buffer[base + 2];
                float v3 = current_buffer[base + 3];

                // Branchless stable online update for all 4 elements
                float new_max;

                new_max = fmaxf(thread_max, v0);
                thread_sum = thread_sum * __expf(thread_max - new_max) + __expf(v0 - new_max);
                thread_max = new_max;

                new_max = fmaxf(thread_max, v1);
                thread_sum = thread_sum * __expf(thread_max - new_max) + __expf(v1 - new_max);
                thread_max = new_max;

                new_max = fmaxf(thread_max, v2);
                thread_sum = thread_sum * __expf(thread_max - new_max) + __expf(v2 - new_max);
                thread_max = new_max;

                new_max = fmaxf(thread_max, v3);
                thread_sum = thread_sum * __expf(thread_max - new_max) + __expf(v3 - new_max);
                thread_max = new_max;
            }
        }

        // Warp‑level reduction for this tile's max and sum
        float warp_max_val = warpReduceMax(thread_max);
        float corrected    = thread_sum * __expf(thread_max - warp_max_val);
        float warp_sum_val = warpReduceSum(corrected);

        if (lane_id == 0) {
            warp_max[warp_id] = warp_max_val;
            warp_sum[warp_id] = warp_sum_val;
        }
        __syncthreads();

        // Block‑level reduction to obtain a single (tile_max, tile_sum) pair
        if (warp_id == 0) {
            float val_max = (lane_id < num_warps) ? warp_max[lane_id] : -INFINITY;
            float val_sum = (lane_id < num_warps) ? warp_sum[lane_id] : 0.0f;
            float tile_max = warpReduceMax(val_max);
            float corr_sum = val_sum * __expf((lane_id < num_warps ? warp_max[lane_id] : -INFINITY) - tile_max);
            float tile_sum = warpReduceSum(corr_sum);
            if (lane_id == 0) {
                *block_tile_max = tile_max;
                *block_tile_sum = tile_sum;
            }
        }
        __syncthreads();

        // Store tile results for parallel global reduction later
        if (warp_id == 0 && lane_id == 0) {
            tile_results[2 * tile]     = *block_tile_max;
            tile_results[2 * tile + 1] = *block_tile_sum;
        }

        // Now wait for the next tile (if any) to finish loading
        asm volatile("cp.async.wait_group 0;");

        // Swap buffers: the just‑finished next‑tile becomes the current one
        float* tmp = current_buffer;
        current_buffer = next_buffer;
        next_buffer    = tmp;
    }

    // ===== Parallel reduction over tile results to compute final global max & sum =====
    __syncthreads();

    // Each warp reduces a contiguous chunk of tile_results
    const int tiles_per_warp = (num_tiles + num_warps - 1) / num_warps;
    int warp_start = warp_id * tiles_per_warp;
    int warp_end   = min(warp_start + tiles_per_warp, num_tiles);

    float w_max = -INFINITY;
    float w_sum = 0.0f;

    for (int i = warp_start + lane_id; i < warp_end; i += 32) {
        float tile_max = tile_results[2 * i];
        float tile_sum = tile_results[2 * i + 1];
        float new_max  = fmaxf(w_max, tile_max);
        w_sum = w_sum * __expf(w_max - new_max) + tile_sum * __expf(tile_max - new_max);
        w_max = new_max;
    }

    float warp_max_val = warpReduceMax(w_max);
    float corrected    = w_sum * __expf(w_max - warp_max_val);
    float warp_sum_val = warpReduceSum(corrected);

    if (lane_id == 0) {
        warp_max[warp_id] = warp_max_val;
        warp_sum[warp_id] = warp_sum_val;
    }
    __syncthreads();

    // Final reduction across warps (executed by warp 0)
    if (warp_id == 0) {
        float val_max = (lane_id < num_warps) ? warp_max[lane_id] : -INFINITY;
        float val_sum = (lane_id < num_warps) ? warp_sum[lane_id] : 0.0f;
        float final_max = warpReduceMax(val_max);
        float corr_sum  = val_sum * __expf((lane_id < num_warps ? warp_max[lane_id] : -INFINITY) - final_max);
        float final_sum = warpReduceSum(corr_sum);
        if (lane_id == 0) {
            *global_max = final_max;
            *global_sum = final_sum;
        }
    }

    // ===== Second pass: compute and write log‑softmax =====
    __syncthreads();  // make global_max / global_sum visible to all threads
    float final_max     = *global_max;
    float final_log_sum = __logf(*global_sum);

    // No shared memory needed for output – each thread directly loads its 4 elements,
    // computes the log-softmax, and stores the result in a vectorized fashion.
    for (int tile = 0; tile < num_tiles; tile++) {
        int tile_start = tile * tile_size;
        int tile_end   = min((tile + 1) * tile_size, row_size);
        int current_tile_size = tile_end - tile_start;
        // Process in chunks of 2048 (blockDim.x * 4) within the tile
        for (int sub = 0; sub < 2; sub++) {
            int base = tid * 4 + sub * chunk_size;
            if (base < current_tile_size) {
                int global_idx = row * row_size + tile_start + base;
                float4 in = __ldg(reinterpret_cast<const float4*>(input + global_idx));
                float4 out;
                out.x = in.x - final_max - final_log_sum;
                out.y = in.y - final_max - final_log_sum;
                out.z = in.z - final_max - final_log_sum;
                out.w = in.w - final_max - final_log_sum;
                *reinterpret_cast<float4*>(output + global_idx) = out;
            }
        }
    }
}
// PART-END

// PART-START
torch::Tensor log_softmax_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(input.dim() == 2, "Input must be 2D tensor");
    TORCH_CHECK(dim == 1, "Only dim=1 is supported");
    TORCH_CHECK(input.is_cuda(), "Input must be on GPU");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "Only float32 supported");
    TORCH_CHECK(input.size(1) % 4 == 0, "Row size must be divisible by 4 for vectorisation");

    auto output = torch::empty_like(input);
    int num_rows = input.size(0);
    int row_size = input.size(1);

    const int block_size  = 512;
    const int num_warps   = block_size / 32;          // 16
    const int tile_size   = 4096;

    const int num_tiles = (row_size + tile_size - 1) / tile_size;

    // Shared memory requirement: reduction arrays (2*num_warps+4) + double buffers (2*tile_size) + tile_results (2*num_tiles)
    int smem_size = (2 * num_warps + 4 + 2 * tile_size + 2 * num_tiles) * sizeof(float);
    TORCH_CHECK(smem_size <= 49152, "Shared memory too large for A100");

    dim3 grid(num_rows);
    dim3 block(block_size);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    log_softmax_kernel<<<grid, block, smem_size, stream>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_rows,
        row_size
    );

    return output;
}
// PART-END