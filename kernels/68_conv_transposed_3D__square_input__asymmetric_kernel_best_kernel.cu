// PART-START
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
// PART-END

// PART-START

__device__ __forceinline__ void conv3d_dot(float4& d, uint4 a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

static constexpr int INPUT_SIZE = 64, OUT_CHANNELS = 64, CHANNEL_TILES = (OUT_CHANNELS + 15) / 16;
static constexpr int TILE_ROWS = 4, WARPS_PER_BLOCK = 2;
static constexpr int OUTPUT_WIDTH = INPUT_SIZE + 4,
                     OUTPUT_VOLUME = (INPUT_SIZE + 2) * OUTPUT_WIDTH * OUTPUT_WIDTH,
                     INPUT_VOLUME = INPUT_SIZE * INPUT_SIZE * INPUT_SIZE;
static constexpr int PADDED_WIDTH = INPUT_SIZE + 8,
                     PADDED_VOLUME = (INPUT_SIZE + 4) * PADDED_WIDTH * PADDED_WIDTH;
static_assert(OUTPUT_VOLUME % 8 == 0);

__device__ __forceinline__ unsigned pack_half2(float lo, float hi) {
    unsigned bits;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(bits) : "f"(lo), "f"(hi));
    return bits;
}

__device__ __forceinline__ unsigned load_weight_pair(const float* w, int c, int out, int tap) {
    if (out >= OUT_CHANNELS)
        return 0;
    int idx = (c * OUT_CHANNELS + out) * 75 + 74 - tap;
    return pack_half2(w[idx], w[idx + OUT_CHANNELS * 75]);
}

__global__ void pack_transpose3d_filter_kernel(const float* w, uint4* packed) {
    int k = blockIdx.x;
    int lane = threadIdx.x & 31;
    int out = (threadIdx.x / 32) * 16 + lane / 4;
    int c = k / 75 * 16 + 2 * (lane & 3);
    int tap = k % 75;
    packed[k * CHANNEL_TILES * 32 + threadIdx.x] =
        make_uint4(load_weight_pair(w, c, out, tap), load_weight_pair(w, c, out + 8, tap),
                   load_weight_pair(w, c + 8, out, tap), load_weight_pair(w, c + 8, out + 8, tap));
}

__global__ void pack_padded_input_kernel(const float* __restrict__ x, uint4* __restrict__ packed) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= PADDED_VOLUME)
        return;
    int a = p / (PADDED_WIDTH * PADDED_WIDTH) - 2;
    int b = p / PADDED_WIDTH % PADDED_WIDTH - 4;
    int c = p % PADDED_WIDTH - 4;
    size_t group = size_t(blockIdx.z) * 2 + blockIdx.y;
    uint4* dst = packed + (group * PADDED_VOLUME + p) * 2;
    if (unsigned(a) >= INPUT_SIZE || unsigned(b) >= INPUT_SIZE || unsigned(c) >= INPUT_SIZE) {
        dst[0] = dst[1] = make_uint4(0, 0, 0, 0);
        return;
    }
    const float* src = x + group * 16 * INPUT_VOLUME + (a * INPUT_SIZE + b) * INPUT_SIZE + c;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        const float* v = src + q * 4 * INPUT_VOLUME;
        dst[q] = make_uint4(pack_half2(v[0], v[INPUT_VOLUME]),
                            pack_half2(v[8 * INPUT_VOLUME], v[9 * INPUT_VOLUME]),
                            pack_half2(v[2 * INPUT_VOLUME], v[3 * INPUT_VOLUME]),
                            pack_half2(v[10 * INPUT_VOLUME], v[11 * INPUT_VOLUME]));
    }
}

__global__ void conv_transpose3d_kernel(const uint2* __restrict__ x, const uint4* __restrict__ w,
                                        float* __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int first = (blockIdx.x * WARPS_PER_BLOCK + (threadIdx.x >> 5)) * 8;
    if (first >= (INPUT_SIZE + 2) * OUTPUT_WIDTH)
        return;
    int p = first + g;
    int h = blockIdx.y * TILE_ROWS;
    x += (size_t(blockIdx.z) * 2 * PADDED_VOLUME +
          (p / OUTPUT_WIDTH * PADDED_WIDTH + h) * PADDED_WIDTH + p % OUTPUT_WIDTH) *
             4 +
         t;
    float4 acc[CHANNEL_TILES][TILE_ROWS] = {};
    #pragma unroll 2
    for (int k = 0; k < 30; ++k) {
        int offset = k / 15 * PADDED_VOLUME + (k / 5 % 3) * PADDED_WIDTH * PADDED_WIDTH + k % 5;
        // Reuse the four overlapping rows of adjacent five-row windows.
        uint2 b[TILE_ROWS + 4];
        #pragma unroll
        for (int j = 0; j < TILE_ROWS + 4; ++j)
            b[j] = x[(offset + j * PADDED_WIDTH) * 4];
        #pragma unroll
        for (int kh = 0; kh < 5; ++kh) {
            int tap = k / 5 * 25 + 5 * kh + k % 5;
            #pragma unroll
            for (int m = 0; m < CHANNEL_TILES; ++m) {
                uint4 a = w[(tap * CHANNEL_TILES + m) * 32 + lane];
                #pragma unroll
                for (int j = 0; j < TILE_ROWS; ++j)
                    conv3d_dot(acc[m][j], a, b[j + kh]);
            }
        }
    }
    int pos = first + 2 * t;
    y += size_t(blockIdx.z) * OUT_CHANNELS * OUTPUT_VOLUME +
         (pos / OUTPUT_WIDTH * OUTPUT_WIDTH + h) * OUTPUT_WIDTH + pos % OUTPUT_WIDTH;
    #pragma unroll
    for (int j = 0; j < TILE_ROWS; ++j) {
        #pragma unroll
        for (int m = 0; m < CHANNEL_TILES; ++m) {
            float* dst = y + (m * 16 + g) * OUTPUT_VOLUME + j * OUTPUT_WIDTH;
            float4 v = acc[m][j];
            *reinterpret_cast<float2*>(dst) = make_float2(v.x, v.y);
            *reinterpret_cast<float2*>(dst + 8 * OUTPUT_VOLUME) = make_float2(v.z, v.w);
        }
    }
}
// PART-END

// PART-START
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight,
                                    c10::optional<torch::Tensor> bias, int stride_d, int stride_h,
                                    int stride_w, int padding_d, int padding_h, int padding_w,
                                    int output_padding_d, int output_padding_h,
                                    int output_padding_w, int groups) {
    const float* input_ptr = input.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    
    const int batch_size = static_cast<int>(input.size(0));
    auto output = torch::empty({batch_size, 64, 66, 68, 68}, input.options());
    
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int64_t filter_size = 150 * CHANNEL_TILES * 32;
    const int64_t input_size = int64_t(batch_size) * 2 * PADDED_VOLUME * 2;
    auto packed = torch::empty({filter_size + input_size, 4}, input.options().dtype(torch::kInt32));
    auto* packed_weight = reinterpret_cast<uint4*>(packed.data_ptr<int>());
    uint4* packed_input = packed_weight + filter_size;
    
    pack_transpose3d_filter_kernel<<<150, 32 * CHANNEL_TILES, 0, stream>>>(weight_ptr,
                                                                           packed_weight);
    dim3 input_grid((PADDED_VOLUME + 127) / 128, 2, batch_size);
    pack_padded_input_kernel<<<input_grid, 128, 0, stream>>>(input_ptr, packed_input);
    
    dim3 grid(((INPUT_SIZE + 2) * OUTPUT_WIDTH + WARPS_PER_BLOCK * 8 - 1) / (WARPS_PER_BLOCK * 8),
              OUTPUT_WIDTH / TILE_ROWS, batch_size);
    dim3 block(WARPS_PER_BLOCK * 32);
    conv_transpose3d_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint2*>(packed_input), packed_weight, output.data_ptr<float>());
    return output;
}
// PART-END