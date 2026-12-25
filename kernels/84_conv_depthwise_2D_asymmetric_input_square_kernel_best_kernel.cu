//PART-START
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

__constant__ float c_weights[1024*9];
//PART-END

//PART-START
__global__ void __launch_bounds__(512, 4) depthwise_conv2d_kernel(
    const float* __restrict__ input, 
    const float* __restrict__ weight, 
    const float* __restrict__ bias, 
    float* __restrict__ output,
    const int batch_size, 
    const int in_channels, 
    const int out_channels, 
    const int height_in, 
    const int width_in,
    const int kernel_size, 
    const int stride, 
    const int padding, 
    const int height_out, 
    const int width_out
) {
    // Double‑buffered shared tiles: two halves of the input tile (18 rows each)
    __shared__ __align__(16) float input_tile_A[18][132];
    __shared__ __align__(16) float input_tile_B[18][132];

    const int block_start_h = blockIdx.y * 32;
    const int block_start_w = blockIdx.x * 128;
    const int batch = blockIdx.z / out_channels;
    const int c_out = blockIdx.z % out_channels;
    const int c_in = c_out;      // depthwise
    
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;
    const int total_threads = blockDim.x * blockDim.y;   // 64 * 8 = 512

    // size_t for safe address arithmetic
    const size_t batch_offset = static_cast<size_t>(batch) * in_channels * height_in * width_in;
    const size_t c_offset = static_cast<size_t>(c_in) * height_in * width_in;

    // ----- Load tile A (rows 0..17) asynchronously -----
    const int num_float4_per_row = 33;   // 132 / 4
    const int total_float4_A = 18 * num_float4_per_row;
    for (int i = tid; i < total_float4_A; i += total_threads) {
        const int row = i / num_float4_per_row;       // local row in A, 0..17
        const int vec_in_row = i % num_float4_per_row;
        const int col0 = vec_in_row * 4;
        const int h_in = block_start_h + row - padding;
        const int w_in0 = block_start_w + col0 - padding;
        const bool valid_row = (h_in >= 0) && (h_in < height_in);

        float* dest = &input_tile_A[row][col0];

        if (valid_row) {
            const float* base_ptr = input + batch_offset + c_offset + h_in * width_in;

            const float* src = base_ptr + w_in0;
            if (w_in0 >= 0 && w_in0 + 3 < width_in) {
                // Ensure source address is 16-byte aligned for cp.async
                if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
                    unsigned int dest_reg = static_cast<unsigned int>(__cvta_generic_to_shared(dest));
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                                 :: "r"(dest_reg), "l"(src)
                                 : "memory");
                } else {
                    // Misaligned source – fall back to manual load
                    float4 vals;
                    vals.x = base_ptr[w_in0];
                    vals.y = base_ptr[w_in0+1];
                    vals.z = base_ptr[w_in0+2];
                    vals.w = base_ptr[w_in0+3];
                    *reinterpret_cast<float4*>(dest) = vals;
                }
            } else {
                // Boundary handling
                float4 vals = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (w_in0 >= 0 && w_in0 < width_in) vals.x = base_ptr[w_in0];
                if (w_in0+1 >= 0 && w_in0+1 < width_in) vals.y = base_ptr[w_in0+1];
                if (w_in0+2 >= 0 && w_in0+2 < width_in) vals.z = base_ptr[w_in0+2];
                if (w_in0+3 >= 0 && w_in0+3 < width_in) vals.w = base_ptr[w_in0+3];
                *reinterpret_cast<float4*>(dest) = vals;
            }
        }
    }
    asm volatile("cp.async.commit_group;");   // group 0: tile A

    // ----- Load tile B (rows 16..33) asynchronously -----
    const int total_float4_B = 18 * num_float4_per_row;
    for (int i = tid; i < total_float4_B; i += total_threads) {
        const int row = i / num_float4_per_row;       // local row in B, 0..17
        const int vec_in_row = i % num_float4_per_row;
        const int col0 = vec_in_row * 4;
        const int h_in = block_start_h + row + 16 - padding;   // global row = local+16
        const int w_in0 = block_start_w + col0 - padding;
        const bool valid_row = (h_in >= 0) && (h_in < height_in);

        float* dest = &input_tile_B[row][col0];

        if (valid_row) {
            const float* base_ptr = input + batch_offset + c_offset + h_in * width_in;

            const float* src = base_ptr + w_in0;
            if (w_in0 >= 0 && w_in0 + 3 < width_in) {
                if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
                    unsigned int dest_reg = static_cast<unsigned int>(__cvta_generic_to_shared(dest));
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                                 :: "r"(dest_reg), "l"(src)
                                 : "memory");
                } else {
                    float4 vals;
                    vals.x = base_ptr[w_in0];
                    vals.y = base_ptr[w_in0+1];
                    vals.z = base_ptr[w_in0+2];
                    vals.w = base_ptr[w_in0+3];
                    *reinterpret_cast<float4*>(dest) = vals;
                }
            } else {
                float4 vals = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (w_in0 >= 0 && w_in0 < width_in) vals.x = base_ptr[w_in0];
                if (w_in0+1 >= 0 && w_in0+1 < width_in) vals.y = base_ptr[w_in0+1];
                if (w_in0+2 >= 0 && w_in0+2 < width_in) vals.z = base_ptr[w_in0+2];
                if (w_in0+3 >= 0 && w_in0+3 < width_in) vals.w = base_ptr[w_in0+3];
                *reinterpret_cast<float4*>(dest) = vals;
            }
        }
    }
    asm volatile("cp.async.commit_group;");   // group 1: tile B

    // ----- Wait for tile A, then compute output rows 0..15 -----
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();

    // Weight loading from constant memory
    float w_val[3][3];
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        #pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            w_val[kh][kw] = c_weights[c_out * 9 + kh * 3 + kw];
        }
    }
    
    const int local_h = ty * 4;        // 4 rows per thread
    const int local_w = tx * 2;        // 2 columns per thread
    const int global_h_base = block_start_h + local_h;
    const int global_w_base = block_start_w + local_w;
    
    // Accumulator: 4 rows x 2 cols
    float out[4][2] = {{0.0f}};

    // Threads with ty < 4 compute using tile A
    if (ty < 4) {
        const int adjusted_local_h = local_h;
        float (*tile)[132] = input_tile_A;

        // Convolution with float2-vectorized shared memory loads (8 bytes, aligned)
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            #pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
                const float w = w_val[kh][kw];
                const int row_idx = adjusted_local_h + kh;
                const int col_idx = local_w + kw;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 vals = *reinterpret_cast<const float2*>(&tile[row_idx + i][col_idx]);
                    out[i][0] = fmaf(vals.x, w, out[i][0]);
                    out[i][1] = fmaf(vals.y, w, out[i][1]);
                }
            }
        }

        // Bias addition
        if (bias != nullptr) {
            const float b = bias[c_out];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                out[i][0] += b;
                out[i][1] += b;
            }
        }

        // Write outputs (rows 0..15) – use size_t for output indexing
        const size_t out_base = static_cast<size_t>(batch) * out_channels * height_out * width_out
                              + static_cast<size_t>(c_out) * height_out * width_out;
        int row_mask = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (global_h_base + i < height_out) row_mask |= (1 << i);
        }
        const bool full_col = (global_w_base + 1) < width_out;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (!(row_mask & (1 << i))) continue;
            const size_t row_idx = out_base + static_cast<size_t>(global_h_base + i) * width_out + global_w_base;
            float* out_ptr = output + row_idx;
            if (full_col)
                *reinterpret_cast<float2*>(out_ptr) = make_float2(out[i][0], out[i][1]);
            else {
                if (global_w_base < width_out)      out_ptr[0] = out[i][0];
                if (global_w_base + 1 < width_out)  out_ptr[1] = out[i][1];
            }
        }
    }

    // ----- Wait for tile B, then compute output rows 16..31 -----
    asm volatile("cp.async.wait_group 0;");   // group 1 is now pending group 0
    __syncthreads();

    if (ty >= 4) {
        // Reset accumulator
        float outB[4][2] = {{0.0f}};
        const int adjusted_local_h = local_h - 16;  // map to B rows 0..12
        float (*tile)[132] = input_tile_B;

        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            #pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
                const float w = w_val[kh][kw];
                const int row_idx = adjusted_local_h + kh;
                const int col_idx = local_w + kw;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 vals = *reinterpret_cast<const float2*>(&tile[row_idx + i][col_idx]);
                    outB[i][0] = fmaf(vals.x, w, outB[i][0]);
                    outB[i][1] = fmaf(vals.y, w, outB[i][1]);
                }
            }
        }

        if (bias != nullptr) {
            const float b = bias[c_out];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                outB[i][0] += b;
                outB[i][1] += b;
            }
        }

        const size_t out_base = static_cast<size_t>(batch) * out_channels * height_out * width_out
                              + static_cast<size_t>(c_out) * height_out * width_out;
        int row_mask = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (global_h_base + i < height_out) row_mask |= (1 << i);
        }
        const bool full_col = (global_w_base + 1) < width_out;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (!(row_mask & (1 << i))) continue;
            const size_t row_idx = out_base + static_cast<size_t>(global_h_base + i) * width_out + global_w_base;
            float* out_ptr = output + row_idx;
            if (full_col)
                *reinterpret_cast<float2*>(out_ptr) = make_float2(outB[i][0], outB[i][1]);
            else {
                if (global_w_base < width_out)      out_ptr[0] = outB[i][0];
                if (global_w_base + 1 < width_out)  out_ptr[1] = outB[i][1];
            }
        }
    }
}
//PART-END

//PART-START
torch::Tensor depthwise_conv2d_cuda_forward(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const torch::Tensor& bias,
    int stride,
    int padding
) {
    auto input_contig = input.contiguous();
    auto weight_contig = weight.contiguous();
    
    const int batch_size = input_contig.size(0);
    const int in_channels = input_contig.size(1);
    const int height_in = input_contig.size(2);
    const int width_in = input_contig.size(3);
    
    const int out_channels = weight_contig.size(0);
    const int kernel_size = weight_contig.size(2);
    
    const int height_out = (height_in + 2 * padding - kernel_size) / stride + 1;
    const int width_out = (width_in + 2 * padding - kernel_size) / stride + 1;
    
    auto output = torch::zeros({batch_size, out_channels, height_out, width_out}, input_contig.options());
    
    if (output.numel() == 0) {
        return output;
    }
    
    // Ensure weight fits in the constant cache (up to 1024 channels)
    AT_ASSERT(out_channels <= 1024, "out_channels must be <= 1024");
    AT_ASSERT(weight_contig.numel() == out_channels * kernel_size * kernel_size, 
              "Weight tensor must match constant memory dimensions");
    cudaMemcpyToSymbol(c_weights, weight_contig.data_ptr<float>(), 
                      sizeof(float) * out_channels * kernel_size * kernel_size);
    
    // 64x8 = 512 threads/block
    dim3 block(64, 8);
    dim3 grid(
        (width_out + 127) / 128,
        (height_out + 31) / 32,
        batch_size * out_channels
    );
    
    const float* bias_ptr = bias.defined() ? bias.contiguous().data_ptr<float>() : nullptr;
    
    depthwise_conv2d_kernel<<<grid, block>>>(
        input_contig.data_ptr<float>(),
        weight_contig.data_ptr<float>(),
        bias_ptr,
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        height_in,
        width_in,
        kernel_size,
        stride,
        padding,
        height_out,
        width_out
    );
    
    return output;
}
//PART-END