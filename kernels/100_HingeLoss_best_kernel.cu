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

__global__ void hinge_loss_reduce_kernel(const float* __restrict__ partial, float* __restrict__ out,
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

__device__ __forceinline__ float hinge_loss_value(float a, float b) {
    float d = 1.f - a * b;
    return d < 0.f ? 0.f : d;
}

template <int B, bool Aligned>
__device__ __forceinline__ float hinge_loss_partial(const float* x, const float* w) {
    float total = 0.f;
    #pragma unroll
    for (int j = 0; j < 2048; j += B) {
        int i = blockIdx.x * 2048 + j + threadIdx.x;
        // Wrap the target index after each prediction row of 8192 float4 packs.
        float4 a = load_float4<Aligned>(x + 4 * i), b = load_float4<Aligned>(w + 4 * (i % 8192));
        total += (hinge_loss_value(a.x, b.x) + hinge_loss_value(a.y, b.y)) +
                 (hinge_loss_value(a.z, b.z) + hinge_loss_value(a.w, b.w));
    }
    return total;
}

// Reuse the target vector across prediction rows.
template <int B>
__global__ void hinge_loss_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                  float* __restrict__ parts) {
    __shared__ float tmp[B / 32];
    float total = 0.f;
    if (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15u) == 0) {
        total = hinge_loss_partial<B, true>(x, w);
    } else {
        total = hinge_loss_partial<B, false>(x, w);
    }
    total = block_sum(total, tmp);
    if (threadIdx.x == 0)
        parts[blockIdx.x] = total;
}
// PART-END

// PART-START
torch::Tensor hinge_loss_cuda(torch::Tensor predictions, torch::Tensor targets) {
    const float* predictions_ptr = predictions.data_ptr<float>();
    const float* targets_ptr = targets.data_ptr<float>();
    const int batch_size = static_cast<int>(predictions.size(0));
    constexpr int block_size = 512;
    // Each block processes one quarter of a 32768-element prediction row.
    const int grid_size = batch_size * 4;
    auto result = torch::empty({}, predictions.options());
    auto partial_sums = torch::empty({grid_size}, predictions.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    
    hinge_loss_kernel<block_size><<<grid_size, block_size, 0, stream>>>(
        predictions_ptr, targets_ptr, partial_sums.data_ptr<float>());
    // The mean includes predictions with zero hinge loss.
    hinge_loss_reduce_kernel<<<1, 512, 0, stream>>>(
        partial_sums.data_ptr<float>(), result.data_ptr<float>(), grid_size, batch_size * 32768);
    return result;
}
// PART-END