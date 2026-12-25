// PART-START
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>

__inline__ __device__ float warpReduceSum(float val) {
    unsigned mask = 0xffffffff;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_xor_sync(mask, val, offset);
    return val;
}
// PART-END

// Part 2: (the main body of the custom kernel function)
// PART-START
__global__ void group_norm_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const int N,
    const int C,
    const int H,
    const int W,
    const int num_groups,
    const float eps
) {
    extern __shared__ float s_buffer[];
    const int group_size = C / num_groups;
    const int group_elements = group_size * H * W;
    const int n = blockIdx.x / num_groups;
    const int g = blockIdx.x % num_groups;
    const int c_start = g * group_size;
    const int group_offset = n * C * H * W + c_start * H * W;
    const float* group_input = input + group_offset;
    
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int num_warps = blockDim.x / 32;
    
    float* warp_sums = s_buffer;
    float* warp_sq_sums = warp_sums + 32;
    float* s_weight = warp_sq_sums + 32;
    float* s_bias = s_weight + group_size;
    
    const int n_vectors = group_elements / 4;
    const int vectors_per_warp = (n_vectors + num_warps - 1) / num_warps;
    const int warp_base = warp_id * vectors_per_warp;
    const int warp_end = min(warp_base + vectors_per_warp, n_vectors);
    
    float thread_sum = 0.0f;
    float thread_sq_sum = 0.0f;
    
    for (int i = warp_base + lane_id; i < warp_end; i += 32) {
        float4 vals = __ldg(reinterpret_cast<const float4*>(&group_input[i * 4]));
        thread_sum += vals.x + vals.y + vals.z + vals.w;
        thread_sq_sum += vals.x*vals.x + vals.y*vals.y + vals.z*vals.z + vals.w*vals.w;
    }
    
    float warp_sum = warpReduceSum(thread_sum);
    float warp_sq_sum = warpReduceSum(thread_sq_sum);
    
    if (lane_id == 0) {
        warp_sums[warp_id] = warp_sum;
        warp_sq_sums[warp_id] = warp_sq_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float v_sum = (lane_id < num_warps) ? warp_sums[lane_id] : 0.0f;
        float v_sq_sum = (lane_id < num_warps) ? warp_sq_sums[lane_id] : 0.0f;
        v_sum = warpReduceSum(v_sum);
        v_sq_sum = warpReduceSum(v_sq_sum);
        
        if (lane_id == 0) {
            warp_sums[0] = v_sum;
            warp_sq_sums[0] = v_sq_sum;
        }
    }
    __syncthreads();
    
    if (tid < group_size) {
        s_weight[tid] = weight[c_start + tid];
        s_bias[tid] = bias[c_start + tid];
    }
    __syncthreads();
    
    const float total_sum = warp_sums[0];
    const float total_sq_sum = warp_sq_sums[0];
    const float mean = total_sum / group_elements;
    const float variance = total_sq_sum / group_elements - mean * mean;
    const float inv_std = rsqrtf(variance + eps);
    
    const int spatial_vectors = H * W / 4;
    const int vec_per_warp_per_channel = (spatial_vectors + num_warps - 1) / num_warps;
    
    for (int c = c_start; c < c_start + group_size; ++c) {
        const int channel_offset = n * C * H * W + c * H * W;
        const float* channel_input = input + channel_offset;
        float* channel_output = output + channel_offset;
        const int local_c = c - c_start;
        const float wgt = s_weight[local_c];
        const float bia = s_bias[local_c];
        
        const int warp_base_spatial = warp_id * vec_per_warp_per_channel;
        const int warp_end_spatial = min(warp_base_spatial + vec_per_warp_per_channel, spatial_vectors);
        
        for (int i = warp_base_spatial + lane_id; i < warp_end_spatial; i += 32) {
            float4 in4 = __ldg(reinterpret_cast<const float4*>(&channel_input[i * 4]));
            float4 out4;
            out4.x = (in4.x - mean) * inv_std * wgt + bia;
            out4.y = (in4.y - mean) * inv_std * wgt + bia;
            out4.z = (in4.z - mean) * inv_std * wgt + bia;
            out4.w = (in4.w - mean) * inv_std * wgt + bia;
            *reinterpret_cast<float4*>(&channel_output[i * 4]) = out4;
        }
    }
}

// Multi-block reduction partial sums kernel
__global__ void group_norm_reduce_partial(
    const float* __restrict__ input,
    float* __restrict__ partial_sums,
    float* __restrict__ partial_sq_sums,
    const int N,
    const int C,
    const int H,
    const int W,
    const int num_groups,
    const int num_red_blocks
) {
    extern __shared__ float s_data[];
    const int group_size = C / num_groups;
    const int group_elements = group_size * H * W;
    const int total_vectors = group_elements / 4;
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int num_warps = blockDim.x / 32;

    const int global_bid = blockIdx.x;
    const int gid = global_bid / num_red_blocks;
    const int bid = global_bid % num_red_blocks;
    const int n = gid / num_groups;
    const int g = gid % num_groups;
    const int c_start = g * group_size;
    const int group_offset = n * C * H * W + c_start * H * W;
    const float* group_input = input + group_offset;

    const int vectors_per_block = (total_vectors + num_red_blocks - 1) / num_red_blocks;
    const int start_vec = bid * vectors_per_block;
    if (start_vec >= total_vectors) {
        // block has no work – write zero to avoid uninitialised memory
        if (tid == 0) {
            partial_sums[global_bid] = 0.0f;
            partial_sq_sums[global_bid] = 0.0f;
        }
        return;
    }
    const int end_vec = min(start_vec + vectors_per_block, total_vectors);
    const int n_vectors = end_vec - start_vec;

    const int vectors_per_warp = (n_vectors + num_warps - 1) / num_warps;
    const int warp_start = warp_id * vectors_per_warp;
    const int warp_end = min(warp_start + vectors_per_warp, n_vectors);

    float thread_sum = 0.0f;
    float thread_sq_sum = 0.0f;
    const float* base_ptr = group_input + start_vec * 4;
    for (int i = warp_start + lane_id; i < warp_end; i += 32) {
        float4 vals = __ldg(reinterpret_cast<const float4*>(base_ptr) + i);
        thread_sum += vals.x + vals.y + vals.z + vals.w;
        thread_sq_sum += vals.x*vals.x + vals.y*vals.y + vals.z*vals.z + vals.w*vals.w;
    }

    thread_sum = warpReduceSum(thread_sum);
    thread_sq_sum = warpReduceSum(thread_sq_sum);

    float* s_warp_sums = s_data;
    float* s_warp_sq_sums = s_warp_sums + 32;
    if (lane_id == 0) {
        s_warp_sums[warp_id] = thread_sum;
        s_warp_sq_sums[warp_id] = thread_sq_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float v_sum = (lane_id < num_warps) ? s_warp_sums[lane_id] : 0.0f;
        float v_sq_sum = (lane_id < num_warps) ? s_warp_sq_sums[lane_id] : 0.0f;
        v_sum = warpReduceSum(v_sum);
        v_sq_sum = warpReduceSum(v_sq_sum);
        if (lane_id == 0) {
            partial_sums[global_bid] = v_sum;
            partial_sq_sums[global_bid] = v_sq_sum;
        }
    }
}

// Final reduction of partial sums to compute group mean and inv_std
__global__ void group_norm_reduce_final(
    const float* __restrict__ partial_sums,
    const float* __restrict__ partial_sq_sums,
    float* __restrict__ group_means,
    float* __restrict__ group_inv_stds,
    const int N,
    const int num_groups,
    const int num_red_blocks,
    const int group_elements,
    const float eps
) {
    extern __shared__ float s_data[];
    const int gid = blockIdx.x;
    if (gid >= N * num_groups) return;
    const int tid = threadIdx.x;
    const int lane_id = tid % 32;
    const int warp_id = tid / 32;

    const int base = gid * num_red_blocks;
    float my_sum = 0.0f;
    float my_sq_sum = 0.0f;
    for (int i = tid; i < num_red_blocks; i += blockDim.x) {
        my_sum += partial_sums[base + i];
        my_sq_sum += partial_sq_sums[base + i];
    }

    my_sum = warpReduceSum(my_sum);
    my_sq_sum = warpReduceSum(my_sq_sum);

    float* s_warp_sums = s_data;
    float* s_warp_sq_sums = s_warp_sums + 32;
    if (lane_id == 0) {
        s_warp_sums[warp_id] = my_sum;
        s_warp_sq_sums[warp_id] = my_sq_sum;
    }
    __syncthreads();

    const int num_warps = (blockDim.x + 31) / 32;
    if (warp_id == 0) {
        float v_sum = (lane_id < num_warps) ? s_warp_sums[lane_id] : 0.0f;
        float v_sq_sum = (lane_id < num_warps) ? s_warp_sq_sums[lane_id] : 0.0f;
        v_sum = warpReduceSum(v_sum);
        v_sq_sum = warpReduceSum(v_sq_sum);
        if (lane_id == 0) {
            float mean = v_sum / group_elements;
            float var = v_sq_sum / group_elements - mean * mean;
            float inv_std = rsqrtf(var + eps);
            group_means[gid] = mean;
            group_inv_stds[gid] = inv_std;
        }
    }
}

// Normalization kernel using precomputed mean and inv_std (multi-block)
__global__ void group_norm_normalize_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ group_means,
    const float* __restrict__ group_inv_stds,
    const int N,
    const int C,
    const int H,
    const int W,
    const int num_groups,
    const int num_spatial_blocks
) {
    const int group_size = C / num_groups;
    const int spatial_size = H * W;
    const int n_vectors = spatial_size / 4;
    
    const int channel_id = blockIdx.x / num_spatial_blocks;
    const int spatial_block_id = blockIdx.x % num_spatial_blocks;
    
    if (channel_id >= N * num_groups * group_size) return;
    const int gid = channel_id / group_size;
    const int local_c = channel_id % group_size;
    const int n = gid / num_groups;
    const int g = gid % num_groups;
    const int c = g * group_size + local_c;
    
    const float mean = group_means[gid];
    const float inv_std = group_inv_stds[gid];
    const float wgt = weight[c];
    const float bia = bias[c];
    
    const float* channel_input = input + n * C * H * W + c * H * W;
    float* channel_output = output + n * C * H * W + c * H * W;
    
    const int vec_per_block = (n_vectors + num_spatial_blocks - 1) / num_spatial_blocks;
    const int start_vec = spatial_block_id * vec_per_block;
    if (start_vec >= n_vectors) return;
    const int end_vec = min(start_vec + vec_per_block, n_vectors);
    const int my_vectors = end_vec - start_vec;
    
    const int tid = threadIdx.x;
    const float* block_input = channel_input + start_vec * 4;
    float* block_output = channel_output + start_vec * 4;
    
    for (int i = tid; i < my_vectors; i += blockDim.x) {
        float4 in4 = __ldg(reinterpret_cast<const float4*>(block_input) + i);
        float4 out4;
        out4.x = (in4.x - mean) * inv_std * wgt + bia;
        out4.y = (in4.y - mean) * inv_std * wgt + bia;
        out4.z = (in4.z - mean) * inv_std * wgt + bia;
        out4.w = (in4.w - mean) * inv_std * wgt + bia;
        reinterpret_cast<float4*>(block_output)[i] = out4;
    }
}
// PART-END

// Part 3: (the top-level interface for encapsulating into a Torch operator)
// PART-START
torch::Tensor group_norm_forward(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int num_groups,
    float eps
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(weight.defined() && bias.defined(), "Weight and bias must be defined");
    
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);
    TORCH_CHECK((H * W) % 4 == 0, "Spatial dimensions must be divisible by 4 for vectorization");
    
    auto output = torch::empty_like(input);
    const int group_size = C / num_groups;
    const int spatial_size = H * W;
    const int group_elements = group_size * spatial_size;
    const int total_groups = N * num_groups;
    
    // Heuristic threshold: use multi‑block reduction when groups are large enough
    const int MBR_THRESH = 8192;
    
    if (group_elements > MBR_THRESH) {
        // --- Multi‑block reduction path ---
        const int max_red_blocks = 256;
        const int chunk_size = 8192; // target elements per reduction block
        int num_red_blocks = (group_elements + chunk_size - 1) / chunk_size;
        if (num_red_blocks > max_red_blocks) num_red_blocks = max_red_blocks;
        if (num_red_blocks < 1) num_red_blocks = 1;
        
        // Allocate temporary buffers
        auto partial_sums = torch::empty({total_groups * num_red_blocks}, input.options());
        auto partial_sq_sums = torch::empty({total_groups * num_red_blocks}, input.options());
        auto group_means = torch::empty({total_groups}, input.options());
        auto group_inv_stds = torch::empty({total_groups}, input.options());
        
        // Phase 1: partial reduction
        const int reduce_block_size = 512;
        const int total_reduce_blocks = total_groups * num_red_blocks;
        const size_t shared_mem_reduce = 64 * sizeof(float);
        group_norm_reduce_partial<<<total_reduce_blocks, reduce_block_size, shared_mem_reduce>>>(
            input.data_ptr<float>(),
            partial_sums.data_ptr<float>(),
            partial_sq_sums.data_ptr<float>(),
            N, C, H, W, num_groups,
            num_red_blocks
        );
        
        // Phase 2: final reduction to obtain mean/inv_std per group
        int final_block_size = 256;
        if (num_red_blocks < 256) final_block_size = ((num_red_blocks + 31) / 32) * 32;
        if (final_block_size < 32) final_block_size = 32;
        group_norm_reduce_final<<<total_groups, final_block_size, shared_mem_reduce>>>(
            partial_sums.data_ptr<float>(),
            partial_sq_sums.data_ptr<float>(),
            group_means.data_ptr<float>(),
            group_inv_stds.data_ptr<float>(),
            N, num_groups,
            num_red_blocks,
            group_elements,
            eps
        );
        
        // Phase 3: normalization with multi‑block spatial splitting when beneficial
        const int spatial_vectors = spatial_size / 4;
        int norm_block_size = 256;
        int num_spatial_blocks = 1;
        if (spatial_vectors > norm_block_size) {
            num_spatial_blocks = (spatial_vectors + norm_block_size - 1) / norm_block_size;
        }
        const int total_norm_blocks = total_groups * group_size * num_spatial_blocks;
        group_norm_normalize_kernel<<<total_norm_blocks, norm_block_size>>>(
            input.data_ptr<float>(),
            output.data_ptr<float>(),
            weight.data_ptr<float>(),
            bias.data_ptr<float>(),
            group_means.data_ptr<float>(),
            group_inv_stds.data_ptr<float>(),
            N, C, H, W, num_groups,
            num_spatial_blocks
        );
        
    } else {
        // --- Single‑block fallback (original algorithm with simplified normalization) ---
        const int num_blocks = total_groups;
        int block_size;
        if (spatial_size >= 262144) {
            if (group_size <= 16) block_size = 512;
            else block_size = 1024;
        } else if (spatial_size >= 65536) {
            block_size = 512;
        } else {
            block_size = 256;
        }
        block_size = std::min(1024, (block_size + 31) / 32 * 32);
        const size_t shared_mem = (64 + 2 * group_size) * sizeof(float);
        
        group_norm_kernel<<<num_blocks, block_size, shared_mem>>>(
            input.data_ptr<float>(),
            output.data_ptr<float>(),
            weight.data_ptr<float>(),
            bias.data_ptr<float>(),
            N, C, H, W, num_groups, eps
        );
    }
    
    return output;
}
// PART-END