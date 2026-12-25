//PART-START
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cfloat>       // for FLT_MAX

// Device-side constant for invalid positions (used as dummy source for cp.async)
__device__ float neg_inf_val = -FLT_MAX;

// Helper to convert a shared memory pointer to a 32‑bit address for cp.async
#define SHARED_ADDR(ptr) ((unsigned int)__cvta_generic_to_shared((void*)(ptr)))

// Inline PTX helpers for asynchronous copy from global to shared memory
__device__ inline void cp_async_float(void* smem, const void* gmem) {
    unsigned int smem_addr = SHARED_ADDR(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(smem_addr), "l"(gmem));
}

__device__ inline void cp_async_commit() {
    asm volatile("cp.async.commit_group;");
}

// Wait until at most 0 pending groups (all completions done)
__device__ inline void cp_async_wait_group0() {
    asm volatile("cp.async.wait_group 0;");
}

// Wait until at most 1 pending group
__device__ inline void cp_async_wait_group1() {
    asm volatile("cp.async.wait_group 1;");
}
//PART-END

//PART-START
// Part 2: (the main body of the custom kernel function)
__global__ void __launch_bounds__(512, 4) max_pool2d_forward_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    const int batch_size,
    const int channels,
    const int height,
    const int width,
    const int pooled_height,
    const int pooled_width,
    const int kernel_size,
    const int stride,
    const int padding,
    const int dilation
) {
    // Specialized branch for kernel_size=4, stride=1, padding=1, dilation=1
    if (kernel_size == 4 && stride == 1 && padding == 1 && dilation == 1) {
        extern __shared__ float smem_dynamic[];
        const int SHM_EXTRA = 3;                     // kernel_size - 1
        const int SHM_HEIGHT = 32 + SHM_EXTRA;       // 35
        const int SHM_WIDTH  = 64 + SHM_EXTRA;       // 67   (output tile width 64 + 3)
        const int SHM_PADDED_WIDTH = 96;             // padded to avoid bank conflicts, multiple of 32

        // Double buffering: two shared memory regions
        float* smem0 = smem_dynamic;
        float* smem1 = smem0 + SHM_HEIGHT * SHM_PADDED_WIDTH;

        const int n = blockIdx.z / channels;
        const int c = blockIdx.z % channels;
        const int tile_start_ph = blockIdx.y * 32;

        const float* __restrict__ input_plane = input + n * channels * height * width + c * height * width;
        float* __restrict__ output_plane = output + n * channels * pooled_height * pooled_width
                                             + c * pooled_height * pooled_width;

        // Each block now processes two consecutive 64-wide output tiles in the width direction
        const int pw_start0 = blockIdx.x * 128;
        const int pw_start1 = pw_start0 + 64;
        const bool valid_tile0 = (pw_start0 < pooled_width);
        const bool valid_tile1 = (pw_start1 < pooled_width);

        const int input_start_h = tile_start_ph - padding;
        const int input_start_w0 = pw_start0 - padding;
        const int input_start_w1 = pw_start1 - padding;

        const int loads_per_row = (SHM_WIDTH + 3) / 4;   // 17
        const int total_loads = loads_per_row * SHM_HEIGHT; // 17*35 = 595
        const int tid = threadIdx.y * blockDim.x + threadIdx.x;  // 0..511

        // ---------------------------------------------------------------
        // Stage 1: load tile 0 input into smem0 using cp.async
        // ---------------------------------------------------------------
        for (int idx = tid; idx < total_loads; idx += blockDim.x * blockDim.y) {
            int row = idx / loads_per_row;
            int col_group = idx % loads_per_row;
            int col = col_group * 4;
            int h_global = input_start_h + row;
            bool h_valid = (h_global >= 0) && (h_global < height);
            int w_global_base = input_start_w0 + col;

            for (int i = 0; i < 4; ++i) {
                int write_col = col + i;
                if (write_col < SHM_WIDTH) {
                    bool w_valid = (w_global_base + i >= 0) && (w_global_base + i < width);
                    const void* src_ptr = (h_valid && w_valid)
                        ? (const void*)(input_plane + h_global * width + w_global_base + i)
                        : (const void*)&neg_inf_val;
                    void* dst_ptr = (void*)(&smem0[row * SHM_PADDED_WIDTH + write_col]);
                    cp_async_float(dst_ptr, src_ptr);
                }
            }
        }
        cp_async_commit();

        // ---------------------------------------------------------------
        // Stage 2: load tile 1 input into smem1 (overlaps with later compute)
        // ---------------------------------------------------------------
        for (int idx = tid; idx < total_loads; idx += blockDim.x * blockDim.y) {
            int row = idx / loads_per_row;
            int col_group = idx % loads_per_row;
            int col = col_group * 4;
            int h_global = input_start_h + row;
            bool h_valid = (h_global >= 0) && (h_global < height);
            int w_global_base = input_start_w1 + col;

            for (int i = 0; i < 4; ++i) {
                int write_col = col + i;
                if (write_col < SHM_WIDTH) {
                    bool w_valid = (w_global_base + i >= 0) && (w_global_base + i < width);
                    const void* src_ptr = (h_valid && w_valid)
                        ? (const void*)(input_plane + h_global * width + w_global_base + i)
                        : (const void*)&neg_inf_val;
                    void* dst_ptr = (void*)(&smem1[row * SHM_PADDED_WIDTH + write_col]);
                    cp_async_float(dst_ptr, src_ptr);
                }
            }
        }
        cp_async_commit();

        // ---------------------------------------------------------------
        // Wait for tile 0 data, then compute tile 0
        // ---------------------------------------------------------------
        cp_async_wait_group1();    // wait until at most 1 pending group (tile0 ready)
        __syncthreads();

        if (valid_tile0) {
            const int ph_local = threadIdx.y * 2;
            const int pw_local = threadIdx.x * 2;
            const int base_idx = ph_local * SHM_PADDED_WIDTH + pw_local;

            float max00 = -FLT_MAX, max01 = -FLT_MAX;
            float max10 = -FLT_MAX, max11 = -FLT_MAX;

            #pragma unroll
            for (int i = 0; i < 5; ++i) {
                const int row_base = base_idx + i * SHM_PADDED_WIDTH;
                const float r0 = smem0[row_base];
                const float r1 = smem0[row_base + 1];
                const float r2 = smem0[row_base + 2];
                const float r3 = smem0[row_base + 3];
                const float r4 = smem0[row_base + 4];

                if (i < 4) {
                    max00 = fmaxf(max00, fmaxf(r0, fmaxf(r1, fmaxf(r2, r3))));
                    max01 = fmaxf(max01, fmaxf(r1, fmaxf(r2, fmaxf(r3, r4))));
                }
                if (i >= 1) {
                    max10 = fmaxf(max10, fmaxf(r0, fmaxf(r1, fmaxf(r2, r3))));
                    max11 = fmaxf(max11, fmaxf(r1, fmaxf(r2, fmaxf(r3, r4))));
                }
            }

            const int ph_global0 = tile_start_ph + ph_local;
            const int pw_global0 = pw_start0 + pw_local;
            const int ph_global1 = ph_global0 + 1;
            const int pw_global1 = pw_global0 + 1;

            if (ph_global0 < pooled_height) {
                if (pw_global0 < pooled_width)
                    output_plane[ph_global0 * pooled_width + pw_global0] = max00;
                if (pw_global1 < pooled_width)
                    output_plane[ph_global0 * pooled_width + pw_global1] = max01;
            }
            if (ph_global1 < pooled_height) {
                if (pw_global0 < pooled_width)
                    output_plane[ph_global1 * pooled_width + pw_global0] = max10;
                if (pw_global1 < pooled_width)
                    output_plane[ph_global1 * pooled_width + pw_global1] = max11;
            }
        }

        // ---------------------------------------------------------------
        // Wait for tile 1 data, then compute tile 1
        // ---------------------------------------------------------------
        cp_async_wait_group0();    // wait until no pending groups (tile1 ready)
        __syncthreads();

        if (valid_tile1) {
            const int ph_local = threadIdx.y * 2;
            const int pw_local = threadIdx.x * 2;
            const int base_idx = ph_local * SHM_PADDED_WIDTH + pw_local;

            float max00 = -FLT_MAX, max01 = -FLT_MAX;
            float max10 = -FLT_MAX, max11 = -FLT_MAX;

            #pragma unroll
            for (int i = 0; i < 5; ++i) {
                const int row_base = base_idx + i * SHM_PADDED_WIDTH;
                const float r0 = smem1[row_base];
                const float r1 = smem1[row_base + 1];
                const float r2 = smem1[row_base + 2];
                const float r3 = smem1[row_base + 3];
                const float r4 = smem1[row_base + 4];

                if (i < 4) {
                    max00 = fmaxf(max00, fmaxf(r0, fmaxf(r1, fmaxf(r2, r3))));
                    max01 = fmaxf(max01, fmaxf(r1, fmaxf(r2, fmaxf(r3, r4))));
                }
                if (i >= 1) {
                    max10 = fmaxf(max10, fmaxf(r0, fmaxf(r1, fmaxf(r2, r3))));
                    max11 = fmaxf(max11, fmaxf(r1, fmaxf(r2, fmaxf(r3, r4))));
                }
            }

            const int ph_global0 = tile_start_ph + ph_local;
            const int pw_global0 = pw_start1 + pw_local;
            const int ph_global1 = ph_global0 + 1;
            const int pw_global1 = pw_global0 + 1;

            if (ph_global0 < pooled_height) {
                if (pw_global0 < pooled_width)
                    output_plane[ph_global0 * pooled_width + pw_global0] = max00;
                if (pw_global1 < pooled_width)
                    output_plane[ph_global0 * pooled_width + pw_global1] = max01;
            }
            if (ph_global1 < pooled_height) {
                if (pw_global0 < pooled_width)
                    output_plane[ph_global1 * pooled_width + pw_global0] = max10;
                if (pw_global1 < pooled_width)
                    output_plane[ph_global1 * pooled_width + pw_global1] = max11;
            }
        }
    }
    // Optimised path for kernel_size=4 (non (1,1,1) parameters)
    else if (kernel_size == 4) {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= batch_size * channels * pooled_height * pooled_width) return;

        const int pw = index % pooled_width;
        const int ph = (index / pooled_width) % pooled_height;
        const int c = (index / (pooled_width * pooled_height)) % channels;
        const int n = index / (pooled_width * pooled_height * channels);

        const int h_start = ph * stride - padding;
        const int w_start = pw * stride - padding;
        const int base = n * channels * height * width + c * height * width;

        const bool h_valid[4] = {
            (h_start + 0 * dilation) >= 0 && (h_start + 0 * dilation) < height,
            (h_start + 1 * dilation) >= 0 && (h_start + 1 * dilation) < height,
            (h_start + 2 * dilation) >= 0 && (h_start + 2 * dilation) < height,
            (h_start + 3 * dilation) >= 0 && (h_start + 3 * dilation) < height
        };
        const bool w_valid[4] = {
            (w_start + 0 * dilation) >= 0 && (w_start + 0 * dilation) < width,
            (w_start + 1 * dilation) >= 0 && (w_start + 1 * dilation) < width,
            (w_start + 2 * dilation) >= 0 && (w_start + 2 * dilation) < width,
            (w_start + 3 * dilation) >= 0 && (w_start + 3 * dilation) < width
        };

        float max_val = -FLT_MAX;
        #pragma unroll
        for (int kh = 0; kh < 4; kh++) {
            const int h = h_start + kh * dilation;
            #pragma unroll
            for (int kw = 0; kw < 4; kw++) {
                const int w = w_start + kw * dilation;
                if (h_valid[kh] && w_valid[kw]) {
                    const float val = __ldg(input + base + h * width + w);
                    max_val = fmaxf(max_val, val);
                }
            }
        }
        output[index] = max_val;
    }
    // Fallback for other kernel sizes
    else {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= batch_size * channels * pooled_height * pooled_width) return;

        const int pw = index % pooled_width;
        const int ph = (index / pooled_width) % pooled_height;
        const int c = (index / (pooled_width * pooled_height)) % channels;
        const int n = index / (pooled_width * pooled_height * channels);

        const int h_start = ph * stride - padding;
        const int w_start = pw * stride - padding;
        const int h_end = min(h_start + (kernel_size - 1) * dilation + 1, height);
        const int w_end = min(w_start + (kernel_size - 1) * dilation + 1, width);
        const int h_start_clamped = max(h_start, 0);
        const int w_start_clamped = max(w_start, 0);
        const int base = n * channels * height * width + c * height * width;

        float max_val = -FLT_MAX;
        for (int h = h_start_clamped; h < h_end; h += dilation) {
            for (int w = w_start_clamped; w < w_end; w += dilation) {
                const float val = __ldg(input + base + h * width + w);
                if (val > max_val) max_val = val;
            }
        }
        output[index] = max_val;
    }
}
//PART-END

//PART-START
torch::Tensor max_pool2d_forward_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    // Get tensor dimensions
    const int batch_size = input.size(0);
    const int channels = input.size(1);
    const int height = input.size(2);
    const int width = input.size(3);

    // Calculate output dimensions
    const int pooled_height = (height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    const int pooled_width  = (width + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    const int total_elements = batch_size * channels * pooled_height * pooled_width;

    // Create output tensor (uninitialized, kernel fills it completely)
    auto output = torch::empty({batch_size, channels, pooled_height, pooled_width}, input.options());

    // Specialized launch configuration for kernel_size=4, stride=1, padding=1, dilation=1
    if (kernel_size == 4 && stride == 1 && padding == 1 && dilation == 1 && total_elements > 0) {
        const int SHM_PADDED_WIDTH = 96;
        const int SHM_HEIGHT = 35;
        // Two shared memory buffers for double buffering
        const int SHM_SIZE = 2 * SHM_HEIGHT * SHM_PADDED_WIDTH * sizeof(float);  // 2*35*96*4 = 26880 bytes

        // Each block now handles 128 output columns (two 64-wide tiles)
        const int grid_x = (pooled_width + 127) / 128;
        const int grid_y = (pooled_height + 31) / 32;
        const int grid_z = batch_size * channels;

        dim3 block_dim(32, 16);   // 512 threads, 32x16 => output tile 64x32 (x2)
        dim3 grid_dim(grid_x, grid_y, grid_z);

        max_pool2d_forward_kernel<<<grid_dim, block_dim, SHM_SIZE>>>(
            input.contiguous().data_ptr<float>(),
            output.data_ptr<float>(),
            batch_size, channels, height, width,
            pooled_height, pooled_width,
            kernel_size, stride, padding, dilation
        );
    }
    // General case launch configuration
    else if (total_elements > 0) {
        const int block_size = 512;          // increased from 256 for better occupancy
        const int grid_size = (total_elements + block_size - 1) / block_size;

        max_pool2d_forward_kernel<<<grid_size, block_size>>>(
            input.contiguous().data_ptr<float>(),
            output.data_ptr<float>(),
            batch_size, channels, height, width,
            pooled_height, pooled_width,
            kernel_size, stride, padding, dilation
        );
    }

    return output;
}
//PART-END