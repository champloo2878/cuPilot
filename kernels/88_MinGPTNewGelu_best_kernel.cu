// PART-START
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>
#include <cstdint>
// PART-END

// PART-START
// Use the tanh approximation to GELU.
__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * (x * x * x))));
}

__device__ __forceinline__ float4 load_float4(const float* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0)
        return *reinterpret_cast<const float4*>(p);
    return make_float4(p[0], p[1], p[2], p[3]);
}

// Each thread evaluates four consecutive elements.
__global__ void gelu_kernel_fp32(const float* __restrict__ x, float4* __restrict__ y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 a = load_float4(x + 4 * i);
    y[i] = make_float4(gelu_tanh(a.x), gelu_tanh(a.y), gelu_tanh(a.z), gelu_tanh(a.w));
}
// PART-END

// PART-START
torch::Tensor gelu_forward_cuda(torch::Tensor input) {
    const float* input_ptr = input.data_ptr<float>();
    auto output = torch::empty(input.sizes(), input.options());
    const int block_size = 512;
    const int grid_size = static_cast<int>(input.size(0)) * (2048 / block_size);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    
    gelu_kernel_fp32<<<grid_size, block_size, 0, stream>>>(
        input_ptr, reinterpret_cast<float4*>(output.data_ptr<float>()));
    return output;
}
// PART-END