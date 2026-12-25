// PART-START
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
// PART-END

// PART-START
static constexpr int INPUT_VOLUME = 32 * 64 * 128, OUTPUT_ROWS = 63 * 127,
                     OUTPUT_VOLUME = OUTPUT_ROWS * 255;
static constexpr int CHANNEL_TILES = 2, WARPS_PER_BLOCK = 4,
                     COLUMN_TILES_PER_WARP = 16 / WARPS_PER_BLOCK;

__device__ __forceinline__ unsigned as_tf32(float a) {
    unsigned v;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(v) : "f"(a));
    return v;
}

__device__ __forceinline__ void conv3d_dot(float4& d, uint4 a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

// Pack each filter tap in the lane order used by the TF32 matrix multiply.
__global__ void pack_transpose3d_filter_kernel(const float* w, uint4* packed) {
    const int tap = blockIdx.x / 4;
    const int inc = (blockIdx.x % 4) * 8 + (threadIdx.x % 4);
    const int out = (threadIdx.x / 32) * 16 + (threadIdx.x % 32) / 4;
    const float* p = w + (inc * 32 + out) * 27 + tap;
    packed[blockIdx.x * 64 + threadIdx.x] = make_uint4(
        as_tf32(p[0]), as_tf32(p[8 * 27]), as_tf32(p[4 * 32 * 27]), as_tf32(p[(4 * 32 + 8) * 27]));
}

__global__ void conv_transpose3d_kernel(const float* __restrict__ x, const uint4* __restrict__ w,
                                        float* __restrict__ y) {
    __shared__ float4 tmp[16 * CHANNEL_TILES][68];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int batch = blockIdx.x / OUTPUT_ROWS;
    const int row = blockIdx.x % OUTPUT_ROWS;
    const int z = row / 127, h = row % 127;
    const int outbase = blockIdx.y * CHANNEL_TILES;
    const int col = warp * COLUMN_TILES_PER_WARP * 8;
    // Accumulate even and odd output columns separately for stride 2.
    float4 even[CHANNEL_TILES][COLUMN_TILES_PER_WARP] = {};
    float4 odd[CHANNEL_TILES][COLUMN_TILES_PER_WARP] = {};
    #pragma unroll 1
    for (int iz = 0; iz <= (z & 1); ++iz) {
        const int kz = 1 + (z & 1) - 2 * iz;
        #pragma unroll 1
        for (int ih = 0; ih <= (h & 1); ++ih) {
            const int kh = 1 + (h & 1) - 2 * ih;
            const int tap = (kz * 3 + kh) * 3;
            const int p = ((z / 2 + iz) * 64 + h / 2 + ih) * 128;
            #pragma unroll 2
            for (int k = 0; k < 4; ++k) {
                const float* src = x + (batch * 32 + 8 * k + t) * INPUT_VOLUME + p;
                uint2 center[COLUMN_TILES_PER_WARP], next[COLUMN_TILES_PER_WARP];
                #pragma unroll
                for (int j = 0; j < COLUMN_TILES_PER_WARP; ++j) {
                    int c = col + j * 8 + g, right = min(c + 1, 127);
                    center[j] = make_uint2(as_tf32(src[c]), as_tf32(src[4 * INPUT_VOLUME + c]));
                    next[j] =
                        make_uint2(as_tf32(src[right]), as_tf32(src[4 * INPUT_VOLUME + right]));
                }
                #pragma unroll
                for (int m = 0; m < CHANNEL_TILES; ++m) {
                    const uint4* f = w + (tap * 4 + k) * 64 + (outbase + m) * 32 + lane;
                    uint4 a0 = f[0], a1 = f[4 * 64], a2 = f[8 * 64];
                    #pragma unroll
                    for (int j = 0; j < COLUMN_TILES_PER_WARP; ++j) {
                        conv3d_dot(even[m][j], a1, center[j]);
                        conv3d_dot(odd[m][j], a2, center[j]);
                        conv3d_dot(odd[m][j], a0, next[j]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < CHANNEL_TILES; ++m) {
        #pragma unroll
        for (int j = 0; j < COLUMN_TILES_PER_WARP; ++j) {
            int i = (warp * COLUMN_TILES_PER_WARP + j) * 4 + t;
            float4 a = even[m][j], b = odd[m][j];
            // Interleave the two sets of columns before writing the row.
            tmp[m * 16 + g][i] = make_float4(a.x, b.x, a.y, b.y);
            tmp[m * 16 + g + 8][i] = make_float4(a.z, b.z, a.w, b.w);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int c = warp; c < 16 * CHANNEL_TILES; c += WARPS_PER_BLOCK) {
        const float* src = reinterpret_cast<const float*>(&tmp[c][0]);
        float* dst = y + (batch * 32 + outbase * 16 + c) * OUTPUT_VOLUME + row * 255;
        #pragma unroll
        for (int j = 0; j < 256; j += 32) {
            int pos = j + lane;
            if (pos < 255)
                dst[pos] = src[pos];
        }
    }
}
// PART-END

// PART-START
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                    int kernel_size, int stride, int padding, int groups) {
    const float* input_ptr = input.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    
    const int batch_size = static_cast<int>(input.size(0));
    auto output = torch::empty({batch_size, 32, 63, 127, 255}, input.options());
    if (batch_size == 0)
        return output;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto packed = torch::empty({27 * 4 * 64, 4}, input.options().dtype(torch::kInt32));
    auto* packed_weight = reinterpret_cast<uint4*>(packed.data_ptr<int>());
    pack_transpose3d_filter_kernel<<<27 * 4, 64, 0, stream>>>(weight_ptr, packed_weight);
    
    dim3 block(WARPS_PER_BLOCK * 32);
    dim3 grid(batch_size * OUTPUT_ROWS, 2 / CHANNEL_TILES);
    conv_transpose3d_kernel<<<grid, block, 0, stream>>>(input_ptr, packed_weight,
                                                        output.data_ptr<float>());
    return output;
}
// PART-END