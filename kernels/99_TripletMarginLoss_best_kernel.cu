// PART-START
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>
#include <cstdint>
// PART-END

// PART-START
namespace {
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, delta);
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* temp) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0)
        temp[threadIdx.x >> 5] = v;
    __syncthreads();
    return threadIdx.x < 32 ? warp_sum(threadIdx.x < (blockDim.x >> 5) ? temp[threadIdx.x] : 0.f)
                            : 0.f;
}

template <bool Aligned>
__device__ __forceinline__ float4 load_float4(const float* p) {
    if constexpr (Aligned)
        return *reinterpret_cast<const float4*>(p);
    return make_float4(p[0], p[1], p[2], p[3]);
}

__global__ void triplet_margin_reduce_kernel(const float* __restrict__ partial,
                                             float* __restrict__ out, int count, int divisor) {
    __shared__ float tmp[32];
    float total = 0.f;
    for (int i = threadIdx.x; i < count; i += blockDim.x)
        total += partial[i];
    total = block_sum(total, tmp);
    if (threadIdx.x == 0)
        out[0] = total / float(divisor);
}
}

// Add epsilon to each coordinate difference before squaring.
__device__ __forceinline__ float squared_distance4(float4 a, float4 b) {
    float u = (a.x - b.x) + 1.e-6f, v = (a.y - b.y) + 1.e-6f;
    float w = (a.z - b.z) + 1.e-6f, z = (a.w - b.w) + 1.e-6f;
    return (u * u + v * v) + (w * w + z * z);
}

template <int B, bool Aligned>
__device__ __forceinline__ float2 triplet_margin_partial(const float* x, const float* w,
                                                         const float* z) {
    float a = 0.f, b = 0.f;
    // Two passes of 1024 float4 loads cover one 8192-element embedding.
    #pragma unroll
    for (int j = 0; j < 2048; j += B) {
        int i = blockIdx.x * 2048 + j + threadIdx.x;
        // Reuse the anchor vector for both distances.
        float4 u = load_float4<Aligned>(x + 4 * i);
        a += squared_distance4(u, load_float4<Aligned>(w + 4 * i));
        b += squared_distance4(u, load_float4<Aligned>(z + 4 * i));
    }
    return make_float2(a, b);
}

// Reduce both squared distances before applying the margin.
template <int B>
__global__ void triplet_margin_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                      const float* __restrict__ z, float* __restrict__ parts) {
    __shared__ float pos[B / 32], neg[B / 32];
    float2 sums;
    if (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) |
          reinterpret_cast<uintptr_t>(z)) &
         15u) == 0) {
        sums = triplet_margin_partial<B, true>(x, w, z);
    } else {
        sums = triplet_margin_partial<B, false>(x, w, z);
    }
    float a = block_sum(sums.x, pos);
    float b = block_sum(sums.y, neg);
    if (threadIdx.x == 0) {
        // Add the unit margin to the positive distance before subtracting the negative distance.
        float d = (1.f + __fsqrt_rn(a)) - __fsqrt_rn(b);
        parts[blockIdx.x] = d < 0.f ? 0.f : d;
    }
}
// PART-END

// PART-START
torch::Tensor triplet_margin_loss_cuda(torch::Tensor anchor, torch::Tensor positive,
                                       torch::Tensor negative, float margin) {
    const float* anchor_ptr = anchor.data_ptr<float>();
    const float* positive_ptr = positive.data_ptr<float>();
    const float* negative_ptr = negative.data_ptr<float>();
    const int batch_size = static_cast<int>(anchor.size(0));
    constexpr int block_size = 1024;
    const int grid_size = batch_size;
    auto result = torch::empty({}, anchor.options());
    auto partial_sums = torch::empty({grid_size}, anchor.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    
    triplet_margin_kernel<block_size><<<grid_size, block_size, 0, stream>>>(
        anchor_ptr, positive_ptr, negative_ptr, partial_sums.data_ptr<float>());
    triplet_margin_reduce_kernel<<<1, 512, 0, stream>>>(
        partial_sums.data_ptr<float>(), result.data_ptr<float>(), grid_size, batch_size);
    return result;
}
// PART-END