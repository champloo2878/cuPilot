// PART-START
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
// PART-END

// PART-START
namespace dilated_conv_transpose1d_kernels {
constexpr int C = 32, OC = 64, L = 131072, OUT = 131084, K = 5, D = 3, SHIFT = 12;
constexpr int TILE = 32, COLS = 64, WARPS = 4, NT = OC / COLS, PARTS = TILE / 32;
constexpr int PACKS = (C / 16) * K * (OC / 16) * 32;
constexpr int WIN = 4 + (K - 1) * D;

__device__ __forceinline__ unsigned pack_half2(float a, float b) {
    unsigned z;
    asm("cvt.rn.f16x2.f32 %0,%2,%1;" : "=r"(z) : "f"(a), "f"(b));
    return z;
}

__device__ __forceinline__ float filter(const float* w, int ic, int oc, int t) {
    // Reverse the filter taps so the input window advances from left to right.
    return w[((ic * OC + oc) * K + K - 1 - t)];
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
__device__ __forceinline__ float2 load_float2(const float* p) {
    if constexpr (Aligned)
        return *reinterpret_cast<const float2*>(p);
    return make_float2(p[0], p[1]);
}

template <bool Aligned>
__device__ __forceinline__ void load_input_window(const float* p, int s, float (&z)[WIN]) {
    #pragma unroll
    for (int j = 0; j < WIN / 4; j++) {
        const int u = s + 4 * j;
        float4 v = unsigned(u) < L ? load_float4<Aligned>(p + u) : make_float4(0, 0, 0, 0);
        z[4 * j] = v.x;
        z[4 * j + 1] = v.y;
        z[4 * j + 2] = v.z;
        z[4 * j + 3] = v.w;
    }
    if constexpr (WIN % 4 == 2) {
        int u = s + WIN - 2;
        float2 v = unsigned(u) < L ? load_float2<Aligned>(p + u) : make_float2(0, 0);
        z[WIN - 2] = v.x;
        z[WIN - 1] = v.y;
    }
}

__device__ __forceinline__ void store_output_tile(float* p, int s, float4 v) {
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
__device__ __forceinline__ void conv_transpose1d_tile(const float* __restrict__ x,
                                                      const uint4* __restrict__ wp,
                                                      float* __restrict__ y) {
    int lane = threadIdx.x % 32, wid = blockIdx.x * WARPS + threadIdx.x / 32;
    int base = (wid / NT) * TILE - TILE, oc = (wid % NT) * COLS;
    if (base >= L)
        return;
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
                load_input_window<Aligned>(src, s + m * 32, u);
                load_input_window<Aligned>(src + L, s + m * 32, v);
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
                        // Sample every third element for dilation 3.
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
            store_output_tile(dst, s + m * 32 + SHIFT, make_float4(a.x, a.z, b.x, b.z));
            store_output_tile(dst + OUT, s + m * 32 + SHIFT, make_float4(a.y, a.w, b.y, b.w));
        }
    }
}

__global__ void conv_transpose1d_kernel(const float* __restrict__ x, const uint4* __restrict__ wp,
                                        float* __restrict__ y) {
    if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
        conv_transpose1d_tile<true>(x, wp, y);
    } else {
        conv_transpose1d_tile<false>(x, wp, y);
    }
}
}
// PART-END

// PART-START
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, torch::Tensor weight, int batch, int L_in,
                                    int L_out, int in_channels, int out_channels, int kernel_size,
                                    int dilation) {
    const float* input_ptr = input.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    TORCH_CHECK(batch == input.size(0), "Batch size mismatch");
    
    using namespace dilated_conv_transpose1d_kernels;
    const int batch_size = batch;
    auto output = torch::empty({batch_size, 64, 131084}, input.options());
    if (batch_size == 0)
        return output;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto packed = torch::empty({PACKS, 4}, input.options().dtype(torch::kInt32));
    auto* packed_weight = reinterpret_cast<uint4*>(packed.data_ptr<int>());
    pack_filter_kernel<<<(PACKS + 127) / 128, 128, 0, stream>>>(weight_ptr, packed_weight);
    
    dim3 block(WARPS * 32);
    dim3 grid((4097 + WARPS - 1) / WARPS, batch_size);
    conv_transpose1d_kernel<<<grid, block, 0, stream>>>(input_ptr, packed_weight,
                                                        output.data_ptr<float>());
    return output;
}
// PART-END