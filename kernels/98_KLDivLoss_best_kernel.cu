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

__global__ void kl_div_reduce_kernel(const float* __restrict__ partial, float* __restrict__ out,
                                     int count, int divisor) {
    __shared__ float tmp[32];
    float total = 0.f;
    for (int i = threadIdx.x; i < count; i += blockDim.x)
        total += partial[i];
    total = block_sum(total, tmp);
    if (threadIdx.x == 0)
        out[0] = total / float(divisor);
}
}

// Use the limit of t * log(t) at t = 0.
__device__ __forceinline__ float kl_div_value(float a, float b) {
    float term = b == 0.f ? 0.f : b * logf(b);
    return term - b * logf(a);
}

template <int B, bool Aligned>
__device__ __forceinline__ float kl_div_partial(const float* x, const float* w) {
    float total = 0.f;
    #pragma unroll
    for (int j = 0; j < 2048; j += B) {
        int i = blockIdx.x * 2048 + j + threadIdx.x;
        float4 a = load_float4<Aligned>(x + 4 * i), b = load_float4<Aligned>(w + 4 * i);
        total += (kl_div_value(a.x, b.x) + kl_div_value(a.y, b.y)) +
                 (kl_div_value(a.z, b.z) + kl_div_value(a.w, b.w));
    }
    return total;
}

// Sum the KL terms before dividing by the batch size.
template <int B>
__global__ void kl_div_kernel(const float* __restrict__ x, const float* __restrict__ w,
                              float* __restrict__ parts) {
    __shared__ float tmp[B / 32];
    float total;
    if (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15u) == 0) {
        total = kl_div_partial<B, true>(x, w);
    } else {
        total = kl_div_partial<B, false>(x, w);
    }
    total = block_sum(total, tmp);
    if (threadIdx.x == 0)
        parts[blockIdx.x] = total;
}
// PART-END

// PART-START
torch::Tensor kl_div_forward_cuda(torch::Tensor predictions, torch::Tensor targets) {
    const float* predictions_ptr = predictions.data_ptr<float>();
    const float* targets_ptr = targets.data_ptr<float>();
    const int batch_size = static_cast<int>(predictions.size(0));
    constexpr int block_size = 512;
    const int grid_size = batch_size * 2;
    auto result = torch::empty({}, predictions.options());
    auto partial_sums = torch::empty({grid_size}, predictions.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    
    kl_div_kernel<block_size><<<grid_size, block_size, 0, stream>>>(predictions_ptr, targets_ptr,
                                                                    partial_sums.data_ptr<float>());
    kl_div_reduce_kernel<<<1, 512, 0, stream>>>(partial_sums.data_ptr<float>(),
                                                result.data_ptr<float>(), grid_size, batch_size);
    return result;
}
// PART-END