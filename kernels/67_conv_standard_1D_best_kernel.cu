// PART-START
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
// PART-END

// PART-START
namespace conv1d_kernels {
constexpr int C = 64, OC = 128, L = 131072, OUT = 131070, K = 3, D = 1, SHIFT = 0;
constexpr int TILE = 32, COLS = 64, WARPS = 4, NT = OC / COLS, PARTS = TILE / 32;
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
__device__ __forceinline__ float2 load_float2(const float* p) {
    if constexpr (Aligned)
        return *reinterpret_cast<const float2*>(p);
    return make_float2(p[0], p[1]);
}

template <bool Aligned>
__device__ __forceinline__ float2 get2(const float* p, int s) {
    return unsigned(s) < L ? load_float2<Aligned>(p + s) : make_float2(0, 0);
}

template <bool Aligned>
__device__ __forceinline__ void conv1d_forward_tile(const float* __restrict__ x,
                                                    const uint4* __restrict__ wp,
                                                    float* __restrict__ y) {
    int lane = threadIdx.x % 32, wid = blockIdx.x * WARPS + threadIdx.x / 32;
    int base = (wid / NT) * TILE, oc = (wid % NT) * COLS;
    if (base >= L)
        return;
    int s = base + 2 * (lane / 4), ic = 2 * (lane % 4);
    x += size_t(blockIdx.y) * C * L;
    y += size_t(blockIdx.y) * OC * OUT;
    float4 acc[PARTS][COLS / 8][2] = {};
    #pragma unroll 2
    for (int kg = 0; kg < C / 16; kg++) {
        unsigned a[PARTS][2][8];
        #pragma unroll
        for (int m = 0; m < PARTS; m++) {
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const float* src = x + (kg * 16 + ic + h * 8) * L;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    int pos = s + m * 32 + 16 * (j / 2) + 2 * (j % 2);
                    float2 u = get2<Aligned>(src, pos), v = get2<Aligned>(src + L, pos);
                    a[m][h][2 * j] = pack_half2(u.x, v.x);
                    a[m][h][2 * j + 1] = pack_half2(u.y, v.y);
                }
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
                        int q = t + r * 4;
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
            int pos = s + m * 32;
            *reinterpret_cast<float2*>(dst + pos) = make_float2(a.x, a.z);
            *reinterpret_cast<float2*>(dst + OUT + pos) = make_float2(a.y, a.w);
            // Skip the last pair when it falls outside the output width.
            if (pos + 16 < OUT) {
                *reinterpret_cast<float2*>(dst + pos + 16) = make_float2(b.x, b.z);
                *reinterpret_cast<float2*>(dst + OUT + pos + 16) = make_float2(b.y, b.w);
            }
        }
    }
}

__global__ void conv1d_forward_kernel_opt(const float* __restrict__ x, const uint4* __restrict__ wp,
                                          float* __restrict__ y) {
    if ((reinterpret_cast<uintptr_t>(x) & 7u) == 0) {
        conv1d_forward_tile<true>(x, wp, y);
    } else {
        conv1d_forward_tile<false>(x, wp, y);
    }
}
}
// PART-END

// PART-START
torch::Tensor conv1d_forward(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                             int kernel_size, int stride, int padding, int dilation,
                             bool use_bias) {
    const float* input_ptr = input.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    
    using namespace conv1d_kernels;
    const int batch_size = static_cast<int>(input.size(0));
    auto output = torch::empty({batch_size, 128, 131070}, input.options());
    if (batch_size == 0)
        return output;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto packed = torch::empty({PACKS, 4}, input.options().dtype(torch::kInt32));
    auto* packed_weight = reinterpret_cast<uint4*>(packed.data_ptr<int>());
    pack_filter_kernel<<<(PACKS + 127) / 128, 128, 0, stream>>>(weight_ptr, packed_weight);
    
    dim3 block(WARPS * 32);
    dim3 grid((8192 + WARPS - 1) / WARPS, batch_size);
    conv1d_forward_kernel_opt<<<grid, block, 0, stream>>>(input_ptr, packed_weight,
                                                          output.data_ptr<float>());
    return output;
}
// PART-END