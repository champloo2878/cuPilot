// PART-START
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>
// PART-END

// PART-START
namespace l2_norm_kernels {

constexpr int THREADS = 1024;

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int k = 16; k > 0; k >>= 1)
        v += __shfl_down_sync(0xffffffff, v, k);
    return v;
}

__device__ __forceinline__ float block_sum(float v) {
    __shared__ float sums[THREADS / 32];
    v = warp_sum(v);
    int lane = threadIdx.x & 31;
    if (!lane)
        sums[threadIdx.x / 32] = v;
    __syncthreads();
    if (threadIdx.x < 32)
        v = warp_sum(lane < THREADS / 32 ? sums[lane] : 0.f);
    return v;
}

constexpr int CACHED_PACKS = 8;
constexpr int PACKS = 16384 / THREADS;
constexpr int SHARED_BYTES = THREADS * CACHED_PACKS * sizeof(float4);

template <bool Aligned>
__device__ __forceinline__ float4 load_float4(const float* p) {
    if constexpr (Aligned)
        return *reinterpret_cast<const float4*>(p);
    return make_float4(p[0], p[1], p[2], p[3]);
}

template <bool Aligned>
__device__ __forceinline__ void l2_normalize_row(const float* __restrict__ x,
                                                 float* __restrict__ y) {
    extern __shared__ float4 cached[];
    float4 reg[PACKS - CACHED_PACKS];
    __shared__ float inv;
    int t = threadIdx.x;
    int start = blockIdx.x * 65535;
    // Handle three edge elements separately to keep the output stores aligned.
    int head = blockIdx.x & 3;
    const float* src = x + start + head;
    float4* dst = reinterpret_cast<float4*>(y + start + head);
    int edge = start + t + (t < head ? 0 : 65532);
    float a = t < 3 ? x[edge] : 0.f;
    float v = a * a;
    #pragma unroll
    for (int j = 0; j < PACKS; ++j) {
        int i = t + j * THREADS;
        float4 u = i < 16383 ? load_float4<Aligned>(src + 4 * i) : make_float4(0.f, 0.f, 0.f, 0.f);
        if (j < CACHED_PACKS)
            cached[i] = u;
        else
            reg[j - CACHED_PACKS] = u;
        v += (u.x * u.x + u.y * u.y) + (u.z * u.z + u.w * u.w);
    }
    float sum = block_sum(v);
    if (t == 0)
        inv = rsqrtf(sum);
    __syncthreads();
    float r = inv;
    #pragma unroll
    for (int j = 0; j < PACKS; ++j) {
        int i = t + j * THREADS;
        float4 u = j < CACHED_PACKS ? cached[i] : reg[j - CACHED_PACKS];
        if (i < 16383)
            dst[i] = make_float4(u.x * r, u.y * r, u.z * r, u.w * r);
    }
    if (t < 3)
        y[edge] = a * r;
}

__global__ void __launch_bounds__(THREADS)
    l2_normalize_kernel(const float* __restrict__ x, float* __restrict__ y) {
    if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
        l2_normalize_row<true>(x, y);
    } else {
        l2_normalize_row<false>(x, y);
    }
}
}
// PART-END

// PART-START
torch::Tensor l2_norm_cuda(torch::Tensor input) {
    const float* input_ptr = input.data_ptr<float>();
    using namespace l2_norm_kernels;
    const int batch_size = static_cast<int>(input.size(0));
    auto output = torch::empty(input.sizes(), input.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    
    dim3 grid(batch_size);
    dim3 block(THREADS);
    C10_CUDA_CHECK(cudaFuncSetAttribute(l2_normalize_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, SHARED_BYTES));
    l2_normalize_kernel<<<grid, block, SHARED_BYTES, stream>>>(input_ptr, output.data_ptr<float>());
    return output;
}
// PART-END