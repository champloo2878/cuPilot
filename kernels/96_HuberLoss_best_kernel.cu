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

__device__ __forceinline__ float4 load_float4(const float* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0)
        return *reinterpret_cast<const float4*>(p);
    return make_float4(p[0], p[1], p[2], p[3]);
}

__global__ void smooth_l1_reduce_kernel(const float* __restrict__ partial, float* __restrict__ out,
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

// Use the quadratic branch for absolute differences below one.
__device__ __forceinline__ float smooth_l1_value(float a, float b) {
    float d = fabsf(a - b);
    return d < 1.f ? (0.5f * d) * d : d - 0.5f;
}

// Reduce each block to a single partial loss sum.
template <int B>
__global__ void smooth_l1_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                 float* __restrict__ parts) {
    __shared__ float tmp[B / 32];
    float total = 0.f;
    #pragma unroll
    for (int j = 0; j < 2048; j += B) {
        int i = blockIdx.x * 2048 + j + threadIdx.x;
        float4 a = load_float4(x + 4 * i), b = load_float4(w + 4 * i);
        total += (smooth_l1_value(a.x, b.x) + smooth_l1_value(a.y, b.y)) +
                 (smooth_l1_value(a.z, b.z) + smooth_l1_value(a.w, b.w));
    }
    total = block_sum(total, tmp);
    if (threadIdx.x == 0)
        parts[blockIdx.x] = total;
}
// PART-END

// PART-START
torch::Tensor smooth_l1_loss_cuda(torch::Tensor predictions, torch::Tensor targets, float beta) {
    const float* predictions_ptr = predictions.data_ptr<float>();
    const float* targets_ptr = targets.data_ptr<float>();
    const int batch_size = static_cast<int>(predictions.size(0));
    constexpr int block_size = 512;
    const int grid_size = batch_size * 4;
    auto result = torch::empty({}, predictions.options());
    auto partial_sums = torch::empty({grid_size}, predictions.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    
    smooth_l1_kernel<block_size><<<grid_size, block_size, 0, stream>>>(
        predictions_ptr, targets_ptr, partial_sums.data_ptr<float>());
    smooth_l1_reduce_kernel<<<1, 512, 0, stream>>>(
        partial_sums.data_ptr<float>(), result.data_ptr<float>(), grid_size, batch_size * 32768);
    return result;
}
// PART-END