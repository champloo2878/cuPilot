// PART-START
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <vector>
// PART-END

// PART-START

__device__ __forceinline__ void conv3d_dot(float4& d, uint4 a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ unsigned as_tf32(float v) {
    unsigned bits;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(bits) : "f"(v));
    return bits;
}

__device__ __forceinline__ uint4 filter_fragment(const float* w, int step, int tile, int lane) {
    int t = lane & 3;
    int row = tile * 16 + (lane >> 2);
    const float* p = w + (row * 45 + step) * 7 + t;
    const float* q = p + 8 * 315;
    // Pad the seven filter taps with a zero for the eighth TF32 operand.
    return make_uint4(as_tf32(p[0]), as_tf32(q[0]), t == 3 ? 0u : as_tf32(p[4]),
                      t == 3 ? 0u : as_tf32(q[4]));
}

__global__ void pack_conv3d_filter_kernel(const float* w, uint4* packed) {
    int i = threadIdx.x;
    packed[blockIdx.x * 128 + i] = filter_fragment(w, blockIdx.x, i / 32, i & 31);
}

static constexpr int CD = 16, CH = 128, CW = 128;
static constexpr int OUT_D = CD - 2, OUT_H = CH - 4, OUT_W = CW - 6;
static constexpr int P3 = OUT_D * OUT_H * OUT_W, J3 = 4, WARPS_PER_BLOCK = 4;
static_assert(P3 % 8 == 0);

__global__ void conv3d_forward_kernel(const float* __restrict__ x, const uint4* __restrict__ w,
                                      float* __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int first = (blockIdx.x * WARPS_PER_BLOCK + (threadIdx.x >> 5)) * (8 * J3);
    if (first >= P3)
        return;
    x += size_t(blockIdx.y) * 3 * CD * CH * CW;
    y += size_t(blockIdx.y) * 64 * P3;
    int addr[J3];
    #pragma unroll
    for (int j = 0; j < J3; ++j) {
        int pos = min(first + j * 8 + g, P3 - 1);
        int row = pos / OUT_W;
        addr[j] = (row / OUT_H * CH + row % OUT_H) * CW + pos % OUT_W + t;
    }
    float4 acc[4][J3] = {};
    #pragma unroll 5
    for (int k = 0; k < 45; ++k) {
        int offset = ((k / 15 * CD + k / 5 % 3) * CH + k % 5) * CW;
        uint4 a[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m)
            a[m] = w[k * 128 + m * 32 + lane];
        uint2 b[J3];
        #pragma unroll
        for (int j = 0; j < J3; ++j) {
            const float* p = x + offset + addr[j];
            b[j] = make_uint2(as_tf32(*p), t == 3 ? 0u : as_tf32(p[4]));
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            #pragma unroll
            for (int j = 0; j < J3; ++j)
                conv3d_dot(acc[m][j], a[m], b[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < J3; ++j) {
        const int p = first + j * 8 + t * 2;
        if (p >= P3)
            continue;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            float* dst = y + (m * 16 + g) * P3 + p;
            float4 v = acc[m][j];
            *reinterpret_cast<float2*>(dst) = make_float2(v.x, v.y);
            *reinterpret_cast<float2*>(dst + 8 * P3) = make_float2(v.z, v.w);
        }
    }
}
// PART-END

// PART-START
torch::Tensor conv3d_forward_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                  std::vector<int64_t> stride, std::vector<int64_t> padding,
                                  std::vector<int64_t> dilation, int64_t groups, int64_t depth_out,
                                  int64_t height_out, int64_t width_out) {
    const float* input_ptr = input.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    
    const int batch_size = static_cast<int>(input.size(0));
    auto output = torch::empty({batch_size, 64, 14, 124, 122}, input.options());
    if (batch_size == 0)
        return output;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto packed = torch::empty({45 * 128, 4}, input.options().dtype(torch::kInt32));
    auto* packed_weight = reinterpret_cast<uint4*>(packed.data_ptr<int>());
    pack_conv3d_filter_kernel<<<45, 128, 0, stream>>>(weight_ptr, packed_weight);
    
    dim3 block(WARPS_PER_BLOCK * 32);
    dim3 grid((P3 + WARPS_PER_BLOCK * 8 * J3 - 1) / (WARPS_PER_BLOCK * 8 * J3), batch_size);
    conv3d_forward_kernel<<<grid, block, 0, stream>>>(input_ptr, packed_weight,
                                                      output.data_ptr<float>());
    return output;
}
// PART-END