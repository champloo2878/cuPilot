//PART-START part1
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_pipeline.h>

#define TILE_D 8
#define TILE_H 16
#define TILE_W 16
#define KERNEL_SIZE 3
#define INPUT_TILE_D (TILE_D + KERNEL_SIZE - 1)   // 10
#define INPUT_TILE_H (TILE_H + KERNEL_SIZE - 1)   // 18
#define INPUT_TILE_W (TILE_W + KERNEL_SIZE - 1)   // 18
#define INPUT_TILE_W_PADDED 20                    // next multiple of 4 for vectorization
#define BLOCK_OUT_CHANNELS 16
#define KERNEL_VOLUME (KERNEL_SIZE * KERNEL_SIZE * KERNEL_SIZE)
//PART-END

//PART-START part2
__global__ void conv3d_forward_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch_size, int in_channels, int out_channels,
    int depth, int height, int width,
    int kernel_size, int stride, int padding,
    int out_depth, int out_height, int out_width,
    int block_out_channel_blocks, int num_tiles
) {
    extern __shared__ float smem[];

    // Shared memory layout: input tile, weight tile, bias tile
    float* input_sm = smem;
    float* weight_sm = &smem[INPUT_TILE_D * in_channels * INPUT_TILE_H * INPUT_TILE_W_PADDED];
    float* bias_sm = &weight_sm[in_channels * KERNEL_VOLUME * BLOCK_OUT_CHANNELS];

    // Block index decomposition
    int total_blocks_per_batch = block_out_channel_blocks * num_tiles;
    int batch_idx = blockIdx.x / total_blocks_per_batch;
    int rem = blockIdx.x % total_blocks_per_batch;
    int out_channel_block = rem / num_tiles;
    int tile_index = rem % num_tiles;

    int num_tiles_w = (out_width + TILE_W - 1) / TILE_W;
    int num_tiles_h = (out_height + TILE_H - 1) / TILE_H;
    int tile_w = tile_index % num_tiles_w;
    int tile_h = (tile_index / num_tiles_w) % num_tiles_h;
    int tile_d = tile_index / (num_tiles_w * num_tiles_h);

    int tile_start_d = tile_d * TILE_D;
    int tile_start_h = tile_h * TILE_H;
    int tile_start_w = tile_w * TILE_W;

    // Input start coordinates in the global frame (stride/padding already applied)
    int input_start_d = tile_start_d * stride - padding;
    int input_start_h = tile_start_h * stride - padding;
    int input_start_w = tile_start_w * stride - padding;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * blockDim.x + tx;
    int block_threads = blockDim.x * blockDim.y;

    int volume = out_depth * out_height * out_width;
    bool channels_contiguous = (volume == 1); // channels occupy consecutive memory slots only when spatial size is 1

    // ----- Load bias into shared memory (vectorized) -----
    float4* bias_sm4 = reinterpret_cast<float4*>(bias_sm);
    int num_bias_vectors = BLOCK_OUT_CHANNELS / 4;
    if (tid < num_bias_vectors) {
        int global_channel_base = out_channel_block * BLOCK_OUT_CHANNELS + tid * 4;
        float4 bias4;
        bias4.x = (bias != nullptr && global_channel_base + 0 < out_channels) ?
                  __ldg(bias + global_channel_base + 0) : 0.0f;
        bias4.y = (bias != nullptr && global_channel_base + 1 < out_channels) ?
                  __ldg(bias + global_channel_base + 1) : 0.0f;
        bias4.z = (bias != nullptr && global_channel_base + 2 < out_channels) ?
                  __ldg(bias + global_channel_base + 2) : 0.0f;
        bias4.w = (bias != nullptr && global_channel_base + 3 < out_channels) ?
                  __ldg(bias + global_channel_base + 3) : 0.0f;
        bias_sm4[tid] = bias4;
    }

    // ----- Load input tile into shared memory using cp.async where possible -----
    int input_vecs_per_tile = INPUT_TILE_D * in_channels * INPUT_TILE_H * (INPUT_TILE_W_PADDED / 4);
    for (int i = tid; i < input_vecs_per_tile; i += block_threads) {
        int w0_index = i % (INPUT_TILE_W_PADDED / 4);
        int h_idx = (i / (INPUT_TILE_W_PADDED / 4)) % INPUT_TILE_H;
        int d_idx = (i / (INPUT_TILE_W_PADDED / 4 * INPUT_TILE_H)) % INPUT_TILE_D;
        int c_in = (i / (INPUT_TILE_W_PADDED / 4 * INPUT_TILE_H * INPUT_TILE_D)) % in_channels;

        int w0 = w0_index * 4;
        int d_abs = input_start_d + d_idx;
        int h_abs = input_start_h + h_idx;
        int w_abs_base = input_start_w + w0;

        int sm_index = d_idx * in_channels * INPUT_TILE_H * INPUT_TILE_W_PADDED +
                       c_in * INPUT_TILE_H * INPUT_TILE_W_PADDED +
                       h_idx * INPUT_TILE_W_PADDED + w0;
        float* smem_ptr = input_sm + sm_index;

        // Use cp.async when the full 16‑byte region is guaranteed to be inside the tensor
        if (d_abs >= 0 && d_abs < depth && h_abs >= 0 && h_abs < height &&
            w_abs_base >= 0 && w_abs_base + 3 < width) {
            int global_base = ((batch_idx * in_channels + c_in) * depth + d_abs) * height * width + h_abs * width;
            const float* global_ptr = input + global_base + w_abs_base;
            __pipeline_memcpy_async(smem_ptr, global_ptr, 16);
        } else {
            // Partial or out‑of‑bounds – fall back to manual load
            float4 val4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (d_abs >= 0 && d_abs < depth && h_abs >= 0 && h_abs < height) {
                int global_base = ((batch_idx * in_channels + c_in) * depth + d_abs) * height * width + h_abs * width;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    int w = w_abs_base + j;
                    if (w >= 0 && w < width) {
                        (&val4.x)[j] = __ldg(input + global_base + w);
                    }
                }
            }
            *reinterpret_cast<float4*>(smem_ptr) = val4;
        }
    }

    // ----- Load weight tile into shared memory using cp.async (element‑wise due to non‑contiguous layout) -----
    float4* weight_sm4 = reinterpret_cast<float4*>(weight_sm);
    int num_weight_vectors = in_channels * KERNEL_VOLUME * (BLOCK_OUT_CHANNELS / 4);
    for (int i = tid; i < num_weight_vectors; i += block_threads) {
        int c_in = i / (KERNEL_VOLUME * (BLOCK_OUT_CHANNELS / 4));
        int rem2 = i % (KERNEL_VOLUME * (BLOCK_OUT_CHANNELS / 4));
        int k_idx = rem2 / (BLOCK_OUT_CHANNELS / 4);
        int vec_idx = rem2 % (BLOCK_OUT_CHANNELS / 4);

        int channel_start = out_channel_block * BLOCK_OUT_CHANNELS + vec_idx * 4;
        int sm_base_idx = (c_in * KERNEL_VOLUME * (BLOCK_OUT_CHANNELS / 4) + k_idx * (BLOCK_OUT_CHANNELS / 4) + vec_idx) * 4;
        float* smem_base = weight_sm + sm_base_idx;

        // If all four output channels are inside bounds, use cp.async for each
        if (channel_start + 3 < out_channels) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int global_out_channel = channel_start + j;
                int weight_idx = (global_out_channel * in_channels + c_in) * KERNEL_VOLUME + k_idx;
                __pipeline_memcpy_async(smem_base + j, weight + weight_idx, 4);
            }
        } else {
            // Partial block – fall back to manual load
            float4 w4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int global_out_channel = channel_start + j;
                if (global_out_channel < out_channels && c_in < in_channels) {
                    int weight_idx = (global_out_channel * in_channels + c_in) * KERNEL_VOLUME + k_idx;
                    (&w4.x)[j] = __ldg(weight + weight_idx);
                }
            }
            int sm_idx = c_in * KERNEL_VOLUME * (BLOCK_OUT_CHANNELS / 4) + k_idx * (BLOCK_OUT_CHANNELS / 4) + vec_idx;
            weight_sm4[sm_idx] = w4;
        }
    }

    // Commit all outstanding async copies and wait for them to complete
    __pipeline_commit();
    __pipeline_wait_prior(0);
    __syncthreads();

    // ---- Convolution over the whole depth tile (one thread per spatial output) ----
    // Each thread computes up to two depths per iteration to increase arithmetic intensity.
    const int out_h = tile_start_h + ty;
    const int out_w = tile_start_w + tx;
    const bool spatial_valid = (out_h < out_height && out_w < out_width);

    const int base_output = batch_idx * out_channels * volume;
    const int base_channel = out_channel_block * BLOCK_OUT_CHANNELS;
    const float4* bias_vec = reinterpret_cast<const float4*>(bias_sm);

    // Process two output depths per iteration where possible
    for (int d_local = 0; d_local < TILE_D; d_local += 2) {
        int out_d0 = tile_start_d + d_local;
        int out_d1 = out_d0 + 1;
        bool valid0 = spatial_valid && (out_d0 < out_depth);
        bool valid1 = spatial_valid && (out_d1 < out_depth) && (d_local + 1 < TILE_D);

        // Skip if both invalid
        if (!valid0 && !valid1) continue;

        // Accumulators for two depths (each holds BLOCK_OUT_CHANNELS/4 float4)
        float4 accum0[BLOCK_OUT_CHANNELS / 4];
        float4 accum1[BLOCK_OUT_CHANNELS / 4];
        #pragma unroll
        for (int c4 = 0; c4 < BLOCK_OUT_CHANNELS / 4; ++c4) {
            accum0[c4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            accum1[c4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        // Convolution inner loops (weight reused across two depths)
        #pragma unroll
        for (int c_in = 0; c_in < in_channels; ++c_in) {
            #pragma unroll
            for (int kd = 0; kd < KERNEL_SIZE; ++kd) {
                int d_idx0 = d_local * stride + kd;
                int d_idx1 = (d_local + 1) * stride + kd;
                #pragma unroll
                for (int kh = 0; kh < KERNEL_SIZE; ++kh) {
                    int h_idx = ty * stride + kh;
                    #pragma unroll
                    for (int kw = 0; kw < KERNEL_SIZE; ++kw) {
                        int w_idx = tx * stride + kw;

                        int sm_base = c_in * INPUT_TILE_H * INPUT_TILE_W_PADDED +
                                      h_idx * INPUT_TILE_W_PADDED +
                                      w_idx;

                        int sm_idx0 = d_idx0 * in_channels * INPUT_TILE_H * INPUT_TILE_W_PADDED + sm_base;
                        int sm_idx1 = d_idx1 * in_channels * INPUT_TILE_H * INPUT_TILE_W_PADDED + sm_base;

                        float in0 = input_sm[sm_idx0];
                        float in1 = (valid1) ? input_sm[sm_idx1] : 0.0f;

                        int k_index = kd * KERNEL_SIZE * KERNEL_SIZE + kh * KERNEL_SIZE + kw;
                        const float4* w_ptr4 = weight_sm4 + (c_in * KERNEL_VOLUME + k_index) * (BLOCK_OUT_CHANNELS / 4);

                        #pragma unroll
                        for (int c4 = 0; c4 < BLOCK_OUT_CHANNELS / 4; ++c4) {
                            float4 w4 = w_ptr4[c4];
                            // accumulate depth 0
                            accum0[c4].x += in0 * w4.x;
                            accum0[c4].y += in0 * w4.y;
                            accum0[c4].z += in0 * w4.z;
                            accum0[c4].w += in0 * w4.w;
                            // accumulate depth 1
                            if (valid1) {
                                accum1[c4].x += in1 * w4.x;
                                accum1[c4].y += in1 * w4.y;
                                accum1[c4].z += in1 * w4.z;
                                accum1[c4].w += in1 * w4.w;
                            }
                        }
                    }
                }
            }
        }

        // Write back depth 0
        if (valid0) {
            int spatial_index0 = out_d0 * out_height * out_width + out_h * out_width + out_w;
            for (int c4 = 0; c4 < BLOCK_OUT_CHANNELS / 4; ++c4) {
                float4 out_val = accum0[c4];
                float4 b4 = bias_vec[c4];
                out_val.x += b4.x;
                out_val.y += b4.y;
                out_val.z += b4.z;
                out_val.w += b4.w;

                int channel_start = base_channel + c4 * 4;
                if (channel_start + 3 < out_channels) {
                    float* out_ptr = output + base_output + channel_start * volume + spatial_index0;
                    if (channels_contiguous && ((uintptr_t)out_ptr % 16 == 0)) {
                        *reinterpret_cast<float4*>(out_ptr) = out_val;
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; j++) {
                            output[base_output + (channel_start + j) * volume + spatial_index0] = (&out_val.x)[j];
                        }
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        int channel = channel_start + j;
                        if (channel < out_channels) {
                            output[base_output + channel * volume + spatial_index0] = (&out_val.x)[j];
                        }
                    }
                }
            }
        }

        // Write back depth 1 (if valid)
        if (valid1) {
            int spatial_index1 = out_d1 * out_height * out_width + out_h * out_width + out_w;
            for (int c4 = 0; c4 < BLOCK_OUT_CHANNELS / 4; ++c4) {
                float4 out_val = accum1[c4];
                float4 b4 = bias_vec[c4];
                out_val.x += b4.x;
                out_val.y += b4.y;
                out_val.z += b4.z;
                out_val.w += b4.w;

                int channel_start = base_channel + c4 * 4;
                if (channel_start + 3 < out_channels) {
                    float* out_ptr = output + base_output + channel_start * volume + spatial_index1;
                    if (channels_contiguous && ((uintptr_t)out_ptr % 16 == 0)) {
                        *reinterpret_cast<float4*>(out_ptr) = out_val;
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; j++) {
                            output[base_output + (channel_start + j) * volume + spatial_index1] = (&out_val.x)[j];
                        }
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        int channel = channel_start + j;
                        if (channel < out_channels) {
                            output[base_output + channel * volume + spatial_index1] = (&out_val.x)[j];
                        }
                    }
                }
            }
        }
    }
}
//PART-END

//PART-START part3
torch::Tensor conv3d_forward(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int stride, int padding
) {
    input = input.contiguous();
    weight = weight.contiguous();

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int depth = input.size(2);
    int height = input.size(3);
    int width = input.size(4);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);

    int out_depth = (depth + 2 * padding - kernel_size) / stride + 1;
    int out_height = (height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::zeros({batch_size, out_channels, out_depth, out_height, out_width}, input.options());

    int block_out_channel_blocks = (out_channels + BLOCK_OUT_CHANNELS - 1) / BLOCK_OUT_CHANNELS;
    int num_tiles_w = (out_width + TILE_W - 1) / TILE_W;
    int num_tiles_h = (out_height + TILE_H - 1) / TILE_H;
    int num_tiles_d = (out_depth + TILE_D - 1) / TILE_D;
    int num_tiles = num_tiles_d * num_tiles_h * num_tiles_w;
    int total_blocks = batch_size * block_out_channel_blocks * num_tiles;

    dim3 grid(total_blocks);
    dim3 block_size(TILE_W, TILE_H);   // 2D thread block (16x16)

    int smem_size = (INPUT_TILE_D * in_channels * INPUT_TILE_H * INPUT_TILE_W_PADDED +
                     in_channels * KERNEL_VOLUME * BLOCK_OUT_CHANNELS +
                     BLOCK_OUT_CHANNELS) * sizeof(float);

    float* bias_ptr = nullptr;
    if (bias.defined()) {
        bias = bias.contiguous();
        bias_ptr = bias.data_ptr<float>();
    }

    conv3d_forward_kernel<<<grid, block_size, smem_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias_ptr,
        output.data_ptr<float>(),
        batch_size, in_channels, out_channels,
        depth, height, width,
        kernel_size, stride, padding,
        out_depth, out_height, out_width,
        block_out_channel_blocks, num_tiles
    );

    return output;
}
//PART-END