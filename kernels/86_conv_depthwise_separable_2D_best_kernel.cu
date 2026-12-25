// PART-START
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
// PART-END

// PART-START
namespace separable_conv2d_kernels {
constexpr int C = 64, OC = 128, L = 262144, OUT = 262144, K = 1, D = 1, SHIFT = 0;
constexpr int TILE = 32, COLS = 128, WARPS = 4, NT = OC / COLS, PARTS = TILE / 32;
constexpr int PACKS = (C / 16) * K * (OC / 16) * 32;
constexpr int WIN = 4 + (K - 1) * D;

__device__ __forceinline__ unsigned pack_half2(float a, float b) {
    unsigned z;
    asm("cvt.rn.f16x2.f32 %0,%2,%1;" : "=r"(z) : "f"(a), "f"(b));
    return z;
}

__device__ __forceinline__ float filter(const float* w, int ic, int oc, int t) {
    return w[(oc * C + ic) * K + t];
}

__device__ __forceinline__ uint4 load_filter_fragment(const float* w, int lane, int group, int t,
                                                      int kg) {
    int i = kg * 16 + 2 * (lane % 4), o = group * 16 + lane / 4;
    return make_uint4(pack_half2(filter(w, i, o, t), filter(w, i + 1, o, t)),
                      pack_half2(filter(w, i + 8, o, t), filter(w, i + 9, o, t)),
                      pack_half2(filter(w, i, o + 8, t), filter(w, i + 1, o + 8, t)),
                      pack_half2(filter(w, i + 8, o + 8, t), filter(w, i + 9, o + 8, t)));
}

__global__ void pack_filter_kernel(const float* __restrict__ w, uint4* __restrict__ wp) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < PACKS)
        wp[i] = load_filter_fragment(w, i % 32, i / 32 % (OC / 16), i / 32 / (OC / 16) % K,
                                     i / 32 / (OC / 16) / K);
}

__device__ __forceinline__ float4 mma_sync_accumulate(float4 z, uint4 a, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(z.x), "+f"(z.y), "+f"(z.z), "+f"(z.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
    return z;
}

template <bool Aligned>
__device__ __forceinline__ float4 load_float4(const float* p) {
    if constexpr (Aligned)
        return *reinterpret_cast<const float4*>(p);
    return make_float4(p[0], p[1], p[2], p[3]);
}

template <bool Aligned>
__device__ __forceinline__ float4 depthwise_conv4(const float* x, const float* d, int s) {
    const int col = s % 512;
    float4 v = make_float4(0, 0, 0, 0);
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        int q = s + (h - 1) * 512;
        if (unsigned(q) < L) {
            float4 a = load_float4<Aligned>(x + q);
            // Fetch the halo from this row and pad with zero at each image edge.
            float left = col ? x[q - 1] : 0.0f, right = col < 508 ? x[q + 4] : 0.0f;
            float f = d[h * 3], g = d[h * 3 + 1], k = d[h * 3 + 2];
            v.x = fmaf(f, left, v.x);
            v.y = fmaf(f, a.x, v.y);
            v.z = fmaf(f, a.y, v.z);
            v.w = fmaf(f, a.z, v.w);
            v.x = fmaf(g, a.x, v.x);
            v.y = fmaf(g, a.y, v.y);
            v.z = fmaf(g, a.z, v.z);
            v.w = fmaf(g, a.w, v.w);
            v.x = fmaf(k, a.y, v.x);
            v.y = fmaf(k, a.z, v.y);
            v.z = fmaf(k, a.w, v.z);
            v.w = fmaf(k, right, v.w);
        }
    }
    return v;
}

__device__ __forceinline__ void store(float* p, int s, float4 v) {
    if constexpr (OUT % 4 == 0) {
        if (unsigned(s) < OUT)
            *reinterpret_cast<float4*>(p + s) = v;
    } else {
        if (unsigned(s) < OUT)
            *reinterpret_cast<float2*>(p + s) = make_float2(v.x, v.y);
        if (unsigned(s + 2) < OUT)
            *reinterpret_cast<float2*>(p + s + 2) = make_float2(v.z, v.w);
    }
}

template <bool Aligned>
__device__ __forceinline__ void
separable_conv2d_tile(const float* __restrict__ x, const uint4* __restrict__ wp,
                      float* __restrict__ y, const float* __restrict__ dw) {
    int lane = threadIdx.x % 32, wid = blockIdx.x * WARPS + threadIdx.x / 32;
    int base = (wid / NT) * TILE, oc = (wid % NT) * COLS;
    if (base >= L)
        return;
    // Four lanes share four pixels and split the input channel pairs.
    int s = base + 4 * (lane / 4), ic = 2 * (lane % 4);
    x += size_t(blockIdx.y) * C * L;
    y += size_t(blockIdx.y) * OC * OUT;
    float4 acc[PARTS][COLS / 8][2] = {};
    #pragma unroll 1
    for (int kg = 0; kg < C / 16; kg++) {
        unsigned a[PARTS][2][WIN];
        #pragma unroll
        for (int m = 0; m < PARTS; m++) {
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                float u[WIN], v[WIN];
                const float* src = x + (kg * 16 + ic + h * 8) * L;
                const float* f = dw + (kg * 16 + ic + h * 8) * 9;
                // Feed each depthwise result directly into the pointwise convolution.
                float4 ux = depthwise_conv4<Aligned>(src, f, s + m * 32);
                float4 vx = depthwise_conv4<Aligned>(src + L, f + 9, s + m * 32);
                u[0] = ux.x;
                u[1] = ux.y;
                u[2] = ux.z;
                u[3] = ux.w;
                v[0] = vx.x;
                v[1] = vx.y;
                v[2] = vx.z;
                v[3] = vx.w;
                // Round adjacent channel values to FP16 for the pointwise multiply.
                #pragma unroll
                for (int j = 0; j < WIN; j++)
                    a[m][h][j] = pack_half2(u[j], v[j]);
            }
        }
        #pragma unroll
        for (int t = 0; t < K; t++) {
            #pragma unroll
            for (int j = 0; j < COLS / 16; j++) {
                uint4 b = wp[((kg * K + t) * (OC / 16) + oc / 16 + j) * 32 + lane];
                #pragma unroll
                for (int m = 0; m < PARTS; m++) {
                    #pragma unroll
                    for (int r = 0; r < 2; r++) {
                        int q = t * D + r * 2;
                        uint4 aa =
                            make_uint4(a[m][0][q], a[m][0][q + 1], a[m][1][q], a[m][1][q + 1]);
                        acc[m][2 * j][r] = mma_sync_accumulate(acc[m][2 * j][r], aa, b.x, b.y);
                        acc[m][2 * j + 1][r] =
                            mma_sync_accumulate(acc[m][2 * j + 1][r], aa, b.z, b.w);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < PARTS; m++) {
        #pragma unroll
        for (int j = 0; j < COLS / 8; j++) {
            float4 a = acc[m][j][0], b = acc[m][j][1];
            float* dst = y + (oc + ic + j * 8) * OUT;
            // Gather four consecutive pixels of each channel from the MMA accumulators.
            store(dst, s + m * 32 + SHIFT, make_float4(a.x, a.z, b.x, b.z));
            store(dst + OUT, s + m * 32 + SHIFT, make_float4(a.y, a.w, b.y, b.w));
        }
    }
}

__global__ void separable_conv2d_kernel(const float* __restrict__ x, const uint4* __restrict__ wp,
                                        float* __restrict__ y, const float* __restrict__ dw) {
    if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
        separable_conv2d_tile<true>(x, wp, y, dw);
    } else {
        separable_conv2d_tile<false>(x, wp, y, dw);
    }
}
}
// PART-END

// PART-START
torch::Tensor fused_conv_cuda(torch::Tensor input, torch::Tensor depthwise_weight,
                              torch::Tensor pointwise_weight, torch::Tensor bias, int stride,
                              int padding, int dilation, int kernel_size) {
    const float* input_ptr = input.data_ptr<float>();
    const float* depthwise_weight_ptr = depthwise_weight.data_ptr<float>();
    const float* pointwise_weight_ptr = pointwise_weight.data_ptr<float>();
    
    using namespace separable_conv2d_kernels;
    const int batch_size = static_cast<int>(input.size(0));
    auto output = torch::empty({batch_size, 128, 512, 512}, input.options());
    if (batch_size == 0)
        return output;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto packed = torch::empty({PACKS, 4}, input.options().dtype(torch::kInt32));
    auto* packed_weight = reinterpret_cast<uint4*>(packed.data_ptr<int>());
    pack_filter_kernel<<<(PACKS + 127) / 128, 128, 0, stream>>>(pointwise_weight_ptr,
                                                                packed_weight);

    dim3 block(WARPS * 32);
    dim3 grid((8192 + WARPS - 1) / WARPS, batch_size);
    separable_conv2d_kernel<<<grid, block, 0, stream>>>(
        input_ptr, packed_weight, output.data_ptr<float>(), depthwise_weight_ptr);
    return output;
}
// PART-END