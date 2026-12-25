// PART-START
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
// PART-END

// PART-START
namespace skinny {
constexpr int H = 32, W = 64, WY = 2, WX = 2, K = 32, N = 32768;
constexpr int R = H / 16, S = W / 8;
constexpr int block_rows = H * WY;

__device__ __forceinline__ unsigned pair_bits(float a, float b) {
    unsigned p;
    asm("cvt.rn.f16x2.f32 %0,%2,%1;" : "=r"(p) : "f"(a), "f"(b));
    return p;
}

__device__ __forceinline__ float2 load_float2(const float* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0)
        return *reinterpret_cast<const float2*>(p);
    return make_float2(p[0], p[1]);
}

// Pack the rounded values and their residuals into separate half-precision fragments.
template <bool Left>
__global__ void pack_matmul_inputs_kernel(const float* __restrict__ x, uint4* __restrict__ dst,
                                          int m) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int row = id / 4, k = 2 * (id & 3);
    unsigned hi[4], lo[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int c = k + j * 8;
        float a, b;
        if constexpr (Left) {
            float2 t = row < m ? load_float2(x + row * K + c) : make_float2(0, 0);
            a = t.x;
            b = t.y;
        } else {
            a = x[c * N + row];
            b = x[(c + 1) * N + row];
        }
        hi[j] = pair_bits(a, b);
        float2 rounded = __half22float2(__floats2half2_rn(a, b));
        lo[j] = pair_bits(a - rounded.x, b - rounded.y);
    }
    int group = (id / 32) * 64 + (id & 31);
    dst[group] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
    dst[group + 32] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
}

__device__ __forceinline__ float4 mm(float4 d, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                     unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    return d;
}

__device__ __forceinline__ float4 mma_sync_accumulate(float4 d, uint4 l, uint4 h, uint4 y) {
    d = mm(d, l.x, h.x, l.y, h.y, y.x, y.y);
    return mm(d, l.z, h.z, l.w, h.w, y.z, y.w);
}

// Each warp accumulates a 32 x 64 tile in FP32.
template <bool Full>
__global__ void __launch_bounds__(WX* WY * 32)
    matmul_kernel(const uint4* __restrict__ left, const uint4* __restrict__ right,
                  float* __restrict__ dst, int m) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int r = (blockIdx.y * WY + warp / WX) * H;
    int c = (blockIdx.x * WX + warp % WX) * W;
    if (!Full && r >= m)
        return;
    uint4 ah[2 * R], al[2 * R], bh[S], bl[S];
    #pragma unroll
    for (int j = 0; j < S; j++) {
        int t = c * 8 + j * 64 + lane;
        bh[j] = right[t];
        bl[j] = right[t + 32];
    }
    #pragma unroll
    for (int i = 0; i < 2 * R; i++) {
        int t = r * 8 + i * 64 + lane;
        ah[i] = left[t];
        al[i] = left[t + 32];
    }
    #pragma unroll
    for (int i = 0; i < R; i++) {
        #pragma unroll
        for (int j = 0; j < S; j++) {
            float4 d = make_float4(0, 0, 0, 0);
            d = mma_sync_accumulate(d, al[2 * i], al[2 * i + 1], bh[j]);
            d = mma_sync_accumulate(d, ah[2 * i], ah[2 * i + 1], bl[j]);
            d = mma_sync_accumulate(d, ah[2 * i], ah[2 * i + 1], bh[j]);
            int row = r + i * 16 + lane / 4, col = c + j * 8 + (lane % 4) * 2;
            if (Full || row < m)
                *reinterpret_cast<float2*>(dst + row * N + col) = make_float2(d.x, d.y);
            if (Full || row + 8 < m)
                *reinterpret_cast<float2*>(dst + (row + 8) * N + col) = make_float2(d.z, d.w);
        }
    }
}
}
// PART-END

// PART-START
torch::Tensor tall_skinny_matmul_cuda(torch::Tensor input, torch::Tensor weight) {
    const float* input_ptr = input.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    
    using namespace skinny;
    const int rows = static_cast<int>(input.size(0));
    auto out = torch::empty({rows, N}, input.options());
    if (rows == 0)
        return out;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int padded_rows = ((rows + block_rows - 1) / block_rows) * block_rows;
    auto storage = torch::empty({padded_rows + N, 8, 4}, input.options().dtype(torch::kInt32));
    auto* packed = reinterpret_cast<uint4*>(storage.data_ptr<int>());
    uint4* packed_weight = packed + 8 * padded_rows;
    pack_matmul_inputs_kernel<true><<<padded_rows / 64, 256, 0, stream>>>(input_ptr, packed, rows);
    pack_matmul_inputs_kernel<false><<<N / 64, 256, 0, stream>>>(weight_ptr, packed_weight, rows);
    
    dim3 grid(N / (W * WX), padded_rows / block_rows);
    dim3 block(WX * WY * 32);
    if (rows == padded_rows) {
        matmul_kernel<true><<<grid, block, 0, stream>>>(
            packed, packed_weight, out.data_ptr<float>(), rows);
    } else {
        matmul_kernel<false><<<grid, block, 0, stream>>>(
            packed, packed_weight, out.data_ptr<float>(), rows);
    }
    return out;
}
// PART-END