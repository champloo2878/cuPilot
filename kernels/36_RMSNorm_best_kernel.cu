//PART-START
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
//PART-END

//PART-START
__global__ void rms_norm_kernel(const float* __restrict__ input, float* __restrict__ output,
                              int batch_size, int features, int dim1, int dim2,
                              float eps, long total_spatial, long feature_stride_val) {
    constexpr int TILE_SPATIAL = 128;
    constexpr int FEATURES = 64;
    constexpr int TILES_PER_BLOCK = 4;

    extern __shared__ float smem[];
    float* tile = smem;  // row‑major: row = feature, col = spatial index

    // 2D grid: blockIdx.y = batch index, blockIdx.x = tile group index
    int batch_idx = blockIdx.y;
    int tile_group = blockIdx.x;

    long batch_base_offset = (long)batch_idx * FEATURES * feature_stride_val;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * blockDim.x + tx;   // 0..127
    int col = tx * 4;                 // 0, 4, 8, ..., 124

    // Process TILES_PER_BLOCK sub‑tiles sequentially
    for (int sub = 0; sub < TILES_PER_BLOCK; ++sub) {
        int tile_idx_global = tile_group * TILES_PER_BLOCK + sub;
        int start_spatial = tile_idx_global * TILE_SPATIAL;
        if (start_spatial >= feature_stride_val) break;

        int end_spatial   = min(start_spatial + TILE_SPATIAL, (int)feature_stride_val);
        int valid_tile    = end_spatial - start_spatial;

        // ---- Cooperative global -> shared memory load with __ldg ----
        if (valid_tile == TILE_SPATIAL) {
            for (int f_group = 0; f_group < FEATURES; f_group += 4) {
                int row = f_group + ty;
                const float* src = input + batch_base_offset + row * feature_stride_val + start_spatial + col;
                float4 vec = __ldg(reinterpret_cast<const float4*>(src));
                tile[row * TILE_SPATIAL + col + 0] = vec.x;
                tile[row * TILE_SPATIAL + col + 1] = vec.y;
                tile[row * TILE_SPATIAL + col + 2] = vec.z;
                tile[row * TILE_SPATIAL + col + 3] = vec.w;
            }
        } else {
            for (int f_group = 0; f_group < FEATURES; f_group += 4) {
                int row = f_group + ty;
                for (int k = 0; k < 4; ++k) {
                    int spatial_idx = start_spatial + col + k;
                    float val = 0.0f;
                    if (spatial_idx < end_spatial)
                        val = __ldg(input + batch_base_offset + row * feature_stride_val + spatial_idx);
                    tile[row * TILE_SPATIAL + col + k] = val;
                }
            }
        }
        __syncthreads();

        // ---- Process one spatial column per thread with 8 accumulators (high ILP) ----
        int local_spatial = tid;
        if (local_spatial < valid_tile) {
            float sum_sq0 = 0.0f, sum_sq1 = 0.0f, sum_sq2 = 0.0f, sum_sq3 = 0.0f;
            float sum_sq4 = 0.0f, sum_sq5 = 0.0f, sum_sq6 = 0.0f, sum_sq7 = 0.0f;

            #pragma unroll
            for (int f = 0; f < FEATURES; f += 8) {
                float v0 = tile[(f + 0) * TILE_SPATIAL + local_spatial];
                float v1 = tile[(f + 1) * TILE_SPATIAL + local_spatial];
                float v2 = tile[(f + 2) * TILE_SPATIAL + local_spatial];
                float v3 = tile[(f + 3) * TILE_SPATIAL + local_spatial];
                float v4 = tile[(f + 4) * TILE_SPATIAL + local_spatial];
                float v5 = tile[(f + 5) * TILE_SPATIAL + local_spatial];
                float v6 = tile[(f + 6) * TILE_SPATIAL + local_spatial];
                float v7 = tile[(f + 7) * TILE_SPATIAL + local_spatial];

                sum_sq0 = fmaf(v0, v0, sum_sq0);
                sum_sq1 = fmaf(v1, v1, sum_sq1);
                sum_sq2 = fmaf(v2, v2, sum_sq2);
                sum_sq3 = fmaf(v3, v3, sum_sq3);
                sum_sq4 = fmaf(v4, v4, sum_sq4);
                sum_sq5 = fmaf(v5, v5, sum_sq5);
                sum_sq6 = fmaf(v6, v6, sum_sq6);
                sum_sq7 = fmaf(v7, v7, sum_sq7);
            }

            float sum_sq = sum_sq0 + sum_sq1 + sum_sq2 + sum_sq3 +
                           sum_sq4 + sum_sq5 + sum_sq6 + sum_sq7;
            float inv_rms = rsqrtf(sum_sq / (float)FEATURES + eps);

            // ---- Normalize and write back to shared memory ----
            #pragma unroll
            for (int f = 0; f < FEATURES; f += 8) {
                float v0 = tile[(f + 0) * TILE_SPATIAL + local_spatial] * inv_rms;
                float v1 = tile[(f + 1) * TILE_SPATIAL + local_spatial] * inv_rms;
                float v2 = tile[(f + 2) * TILE_SPATIAL + local_spatial] * inv_rms;
                float v3 = tile[(f + 3) * TILE_SPATIAL + local_spatial] * inv_rms;
                float v4 = tile[(f + 4) * TILE_SPATIAL + local_spatial] * inv_rms;
                float v5 = tile[(f + 5) * TILE_SPATIAL + local_spatial] * inv_rms;
                float v6 = tile[(f + 6) * TILE_SPATIAL + local_spatial] * inv_rms;
                float v7 = tile[(f + 7) * TILE_SPATIAL + local_spatial] * inv_rms;

                tile[(f + 0) * TILE_SPATIAL + local_spatial] = v0;
                tile[(f + 1) * TILE_SPATIAL + local_spatial] = v1;
                tile[(f + 2) * TILE_SPATIAL + local_spatial] = v2;
                tile[(f + 3) * TILE_SPATIAL + local_spatial] = v3;
                tile[(f + 4) * TILE_SPATIAL + local_spatial] = v4;
                tile[(f + 5) * TILE_SPATIAL + local_spatial] = v5;
                tile[(f + 6) * TILE_SPATIAL + local_spatial] = v6;
                tile[(f + 7) * TILE_SPATIAL + local_spatial] = v7;
            }
        }
        __syncthreads();

        // ---- Cooperative shared -> global store ----
        if (valid_tile == TILE_SPATIAL) {
            for (int f_group = 0; f_group < FEATURES; f_group += 4) {
                int row = f_group + ty;
                float4 vec;
                vec.x = tile[row * TILE_SPATIAL + col + 0];
                vec.y = tile[row * TILE_SPATIAL + col + 1];
                vec.z = tile[row * TILE_SPATIAL + col + 2];
                vec.w = tile[row * TILE_SPATIAL + col + 3];
                float* dst = output + batch_base_offset + row * feature_stride_val + start_spatial + col;
                *reinterpret_cast<float4*>(dst) = vec;
            }
        } else {
            for (int f_group = 0; f_group < FEATURES; f_group += 4) {
                int row = f_group + ty;
                for (int k = 0; k < 4; ++k) {
                    int spatial_idx = start_spatial + col + k;
                    if (spatial_idx < end_spatial) {
                        output[batch_base_offset + row * feature_stride_val + spatial_idx] =
                            tile[row * TILE_SPATIAL + col + k];
                    }
                }
            }
        }
        // Extra synchronization to avoid shared memory interference between sub‑tiles
        __syncthreads();
    }
}
//PART-END

//PART-START
torch::Tensor rms_norm_cuda(torch::Tensor input, float eps) {
    auto input_cont = input.contiguous();
    int batch_size = input_cont.size(0);
    int features = input_cont.size(1);
    int dim1 = input_cont.size(2);
    int dim2 = input_cont.size(3);

    auto output = torch::empty_like(input_cont);
    long feature_stride_val = static_cast<long>(dim1) * dim2;

    constexpr int TILE_SPATIAL  = 128;
    constexpr int FEATURES      = 64;
    constexpr int TILES_PER_BLOCK = 4;
    int grid_y = (feature_stride_val + TILE_SPATIAL * TILES_PER_BLOCK - 1) / (TILE_SPATIAL * TILES_PER_BLOCK);

    // Use 2D grid to avoid expensive division inside the kernel
    dim3 block(32, 4, 1);
    dim3 grid(grid_y, batch_size, 1);
    size_t shared_mem_bytes = FEATURES * TILE_SPATIAL * sizeof(float);

    rms_norm_kernel<<<grid, block, shared_mem_bytes>>>(
        input_cont.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, features, dim1, dim2, eps, 0, feature_stride_val
    );

    return output;
}
//PART-END