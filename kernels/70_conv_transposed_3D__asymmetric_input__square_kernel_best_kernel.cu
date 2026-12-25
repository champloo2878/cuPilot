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

static constexpr int INPUT_SIZE = 96, OUT_CHANNELS = 24, CHANNEL_TILES = (OUT_CHANNELS + 15) / 16;
static constexpr int TILE_ROWS = 7, WARPS_PER_BLOCK = 6;
static constexpr int OUTPUT_WIDTH = INPUT_SIZE + 2,
                     OUTPUT_VOLUME = OUTPUT_WIDTH * OUTPUT_WIDTH * OUTPUT_WIDTH,
                     INPUT_VOLUME = INPUT_SIZE * INPUT_SIZE * INPUT_SIZE;
static constexpr int PADDED_WIDTH = INPUT_SIZE + 4,
                     PADDED_VOLUME = PADDED_WIDTH * PADDED_WIDTH * PADDED_WIDTH;
static_assert(OUTPUT_VOLUME % 8 == 0);

__device__ __forceinline__ unsigned pack_half2(float lo, float hi) {
    unsigned bits;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(bits) : "f"(lo), "f"(hi));
    return bits;
}

__device__ __forceinline__ unsigned load_weight_pair(const float* w, int c, int out, int tap) {
    // Only eight output channels are valid in the second 16-channel tile.
    if (out >= OUT_CHANNELS)
        return 0;
    // Reversing the linear tap index flips all three axes of this 3 x 3 x 3 filter.
    int idx = (c * OUT_CHANNELS + out) * 27 + 26 - tap;
    return pack_half2(w[idx], w[idx + OUT_CHANNELS * 27]);
}

__global__ void pack_transpose3d_filter_kernel(const float* w, uint4* packed) {
    int k = blockIdx.x;
    int lane = threadIdx.x & 31;
    int out = (threadIdx.x / 32) * 16 + lane / 4;
    int c = k / 27 * 16 + 2 * (lane & 3);
    int tap = k % 27;
    packed[k * CHANNEL_TILES * 32 + threadIdx.x] =
        make_uint4(load_weight_pair(w, c, out, tap), load_weight_pair(w, c, out + 8, tap),
                   load_weight_pair(w, c + 8, out, tap), load_weight_pair(w, c + 8, out + 8, tap));
}

static constexpr int WARPS_X = 3, TILE_PLANES = 2, TILE_WIDTH = WARPS_X * 8;
static constexpr int SHARED_ROWS = (TILE_ROWS + 2) * (TILE_PLANES + 2),
                     SHARED_PITCH = TILE_WIDTH + 2;
static constexpr bool DEPTH_MAJOR = true;
static constexpr int INPUT_STRIDE_U = DEPTH_MAJOR ? INPUT_SIZE : INPUT_SIZE * INPUT_SIZE,
                     INPUT_STRIDE_V = DEPTH_MAJOR ? INPUT_SIZE * INPUT_SIZE : INPUT_SIZE;
static constexpr int OUTPUT_STRIDE_U = DEPTH_MAJOR ? OUTPUT_WIDTH : OUTPUT_WIDTH * OUTPUT_WIDTH,
                     OUTPUT_STRIDE_V = DEPTH_MAJOR ? OUTPUT_WIDTH * OUTPUT_WIDTH : OUTPUT_WIDTH;
static_assert(OUTPUT_WIDTH % TILE_ROWS == 0 && OUTPUT_WIDTH % TILE_PLANES == 0 &&
              WARPS_PER_BLOCK == WARPS_X * TILE_PLANES);

__global__ void conv_transpose3d_kernel(const float* __restrict__ x, const uint4* __restrict__ w,
                                        float* __restrict__ y) {
    // Stage the input tile and its halo in shared memory.
    __shared__ uint2 patch[SHARED_ROWS][SHARED_PITCH][4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int u0 = blockIdx.y % (OUTPUT_WIDTH / TILE_PLANES) * TILE_PLANES;
    const int v0 = blockIdx.y / (OUTPUT_WIDTH / TILE_PLANES) * TILE_ROWS;
    const int x0 = blockIdx.x * TILE_WIDTH;
    const int col = (warp % WARPS_X) * 8;
    const int line = warp / WARPS_X;
    x += size_t(blockIdx.z) * 48 * INPUT_VOLUME;
    float4 acc[CHANNEL_TILES][TILE_ROWS] = {};
    #pragma unroll 1
    for (int tile = 0; tile < 3; ++tile) {
        if (tile)
            __syncthreads();
        #pragma unroll 8
        for (int i = warp; i < SHARED_ROWS * 4; i += WARPS_PER_BLOCK) {
            int row = i >> 2;
            int pair = i & 3;
            int u = u0 + row / (TILE_ROWS + 2) - 2;
            int v = v0 + row % (TILE_ROWS + 2) - 2;
            int iw = x0 + lane - 2;
            if (lane < SHARED_PITCH) {
                uint2 values = make_uint2(0, 0);
                if (unsigned(iw) < INPUT_SIZE && unsigned(u) < INPUT_SIZE &&
                    unsigned(v) < INPUT_SIZE) {
                    int index = (tile * 16 + pair * 2) * INPUT_VOLUME + u * INPUT_STRIDE_U +
                                v * INPUT_STRIDE_V + iw;
                    const float* src = x + index;
                    values = make_uint2(pack_half2(src[0], src[INPUT_VOLUME]),
                                        pack_half2(src[8 * INPUT_VOLUME], src[9 * INPUT_VOLUME]));
                }
                // The reader uses the same XOR to recover the channel pair.
                patch[row][lane][pair ^ ((lane >> 2) & 3)] = values;
            }
        }
        __syncthreads();
        // All warps help load the patch before skipping columns past the right edge.
        if (x0 + col >= OUTPUT_WIDTH)
            continue;
        #pragma unroll 3
        for (int r = 0; r < 9; ++r) {
            int u = r / 3;
            int q = col + g + r % 3;
            int base = (line + u) * (TILE_ROWS + 2);
            uint2 b[TILE_ROWS + 2];
            #pragma unroll
            for (int j = 0; j < TILE_ROWS + 2; ++j)
                b[j] = patch[base + j][q][t ^ ((q >> 2) & 3)];
            #pragma unroll
            for (int v = 0; v < 3; ++v) {
                int k = tile * 27 + u * (DEPTH_MAJOR ? 3 : 9) + v * (DEPTH_MAJOR ? 9 : 3) + r % 3;
                #pragma unroll
                for (int m = 0; m < CHANNEL_TILES; ++m) {
                    uint4 a = w[(k * CHANNEL_TILES + m) * 32 + lane];
                    #pragma unroll
                    for (int j = 0; j < TILE_ROWS; ++j)
                        conv3d_dot(acc[m][j], a, b[j + v]);
                }
            }
        }
    }
    const int ow = x0 + col + t * 2;
    if (ow >= OUTPUT_WIDTH)
        return;
    y += size_t(blockIdx.z) * OUT_CHANNELS * OUTPUT_VOLUME + (u0 + line) * OUTPUT_STRIDE_U +
         v0 * OUTPUT_STRIDE_V + ow;
    #pragma unroll
    for (int m = 0; m < CHANNEL_TILES; ++m) {
        #pragma unroll
        for (int j = 0; j < TILE_ROWS; ++j) {
            float* dst = y + (m * 16 + g) * OUTPUT_VOLUME + j * OUTPUT_STRIDE_V;
            float4 z = acc[m][j];
            *reinterpret_cast<float2*>(dst) = make_float2(z.x, z.y);
            if (m * 16 + 8 < OUT_CHANNELS)
                *reinterpret_cast<float2*>(dst + 8 * OUTPUT_VOLUME) = make_float2(z.z, z.w);
        }
    }
}
// PART-END

// PART-START
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, int kernel_size,
                                    int stride, int padding, int dilation, int output_padding) {
    const float* input_ptr = input.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    
    const int batch_size = static_cast<int>(input.size(0));
    auto output = torch::empty({batch_size, 24, 98, 98, 98}, input.options());
    if (batch_size == 0)
        return output;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto packed = torch::empty({81 * 32 * CHANNEL_TILES, 4}, input.options().dtype(torch::kInt32));
    auto* packed_weight = reinterpret_cast<uint4*>(packed.data_ptr<int>());
    pack_transpose3d_filter_kernel<<<81, 32 * CHANNEL_TILES, 0, stream>>>(weight_ptr,
                                                                          packed_weight);

    dim3 block(WARPS_PER_BLOCK * 32);
    dim3 grid((OUTPUT_WIDTH + TILE_WIDTH - 1) / TILE_WIDTH,
              (OUTPUT_WIDTH / TILE_PLANES) * (OUTPUT_WIDTH / TILE_ROWS), batch_size);
    conv_transpose3d_kernel<<<grid, block, 0, stream>>>(input_ptr, packed_weight,
                                                        output.data_ptr<float>());
    return output;
}
// PART-END