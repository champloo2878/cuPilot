// PART-START
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
// PART-END

// PART-START
constexpr int H = 512;
constexpr int W = 1024;
constexpr int CI = 32;
constexpr int CO = 32;
constexpr int KH = 3;
constexpr int KW = 7;
constexpr int OH = 512;
constexpr int OW = 1024;
constexpr int PY = 1;
constexpr int PAD = 4;
constexpr int DY = 1;
constexpr int DX = 1;
constexpr int LEAD = 1;
constexpr int M = 32;
constexpr int MR = 2;
constexpr int TN = 64;
constexpr int S = 8;
constexpr int SPAN = 16;
constexpr int NR = 6;
constexpr int TILES = 16;
constexpr int WEIGHT_VECS = 2688;

__device__ __forceinline__ unsigned pack_half2(float a, float b) {
    unsigned p;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(p) : "f"(a), "f"(b));
    return p;
}

template <bool Aligned>
__device__ __forceinline__ float4 load_float4(const float* p) {
    if constexpr (Aligned)
        return *reinterpret_cast<const float4*>(p);
    return make_float4(p[0], p[1], p[2], p[3]);
}

__device__ __forceinline__ uint4 load4u(const uint4* p) {
    return *p;
}

__device__ __forceinline__ float coeff(const float* w, int m, int c, int r, int s) {
    return w[((c * CO + m) * KH + r) * KW + s];
}

__global__ void pack_filter_kernel(const float* __restrict__ w, uint4* __restrict__ packed) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= WEIGHT_VECS)
        return;
    const int lane = idx & 31;
    const int tile = idx / 32;
    const int m = (tile / (NR * KW * MR)) * M + (tile % MR) * 16 + (lane >> 2);
    const int k = (tile / (KW * MR)) % NR;
    const int c = (k % (CI / 16)) * 16 + (lane & 3) * 2;
    // Reverse both filter axes for the transposed convolution.
    const int r = KH - 1 - k / (CI / 16);
    const int s = KW - 1 - (tile / MR) % KW;
    packed[idx] =
        make_uint4(pack_half2(coeff(w, m, c, r, s), coeff(w, m, c + 1, r, s)),
                   pack_half2(coeff(w, m + 8, c, r, s), coeff(w, m + 8, c + 1, r, s)),
                   pack_half2(coeff(w, m, c + 8, r, s), coeff(w, m, c + 9, r, s)),
                   pack_half2(coeff(w, m + 8, c + 8, r, s), coeff(w, m + 8, c + 9, r, s)));
}

__device__ __forceinline__ void accumulate_tile(float& a, float& b, float& c, float& d,
                                                const uint4& w, unsigned x0, unsigned x1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(a), "+f"(b), "+f"(c), "+f"(d)
        : "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(x0), "r"(x1));
}

template <bool Aligned>
__device__ __forceinline__ void conv_transpose2d_tile(const float* __restrict__ x,
                                                      const uint4* __restrict__ w,
                                                      float* __restrict__ y) {
    // Each warp computes 64 columns of one output row.
    const int id = blockIdx.x * 2 + threadIdx.x / 32;
    if (id >= OH * TILES * (CO / M))
        return;
    const int n = blockIdx.y;
    const int m = id % (CO / M);
    const int ox = (id / (CO / M) % TILES) * TN;
    const int oy = id / ((CO / M) * TILES);
    const int g = (threadIdx.x & 31) / 4;
    const int t = threadIdx.x & 3;
    const uint4* f = w + m * NR * KW * MR * 32 + (threadIdx.x & 31);
    float acc[MR][S][4] = {};
    #pragma unroll 1
    for (int k = 0; k < NR; ++k) {
        const int ck = k % (CI / 16);
        const int ry = k / (CI / 16);
        unsigned values[2][SPAN];
        
        const int iy = oy + ry * DY - PY;
        if ((unsigned)iy >= H)
            continue;
        const int ix = ox + g * S - PAD;
        const float* row = x + ((size_t)n * CI + 16 * ck + 2 * t) * (H * W) + iy * W;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int j = 0; j < SPAN; j += 4) {
                float4 a = make_float4(0, 0, 0, 0);
                float4 b = make_float4(0, 0, 0, 0);
                if ((unsigned)(ix + j) < W) {
                    const float* p = row + h * (8 * H * W) + (ix + j);
                    a = load_float4<Aligned>(p);
                    b = load_float4<Aligned>(p + H * W);
                }
                values[h][j] = pack_half2(a.x, b.x);
                values[h][j + 1] = pack_half2(a.y, b.y);
                values[h][j + 2] = pack_half2(a.z, b.z);
                values[h][j + 3] = pack_half2(a.w, b.w);
            }
        }
        #pragma unroll
        for (int s = 0; s < KW; ++s) {
            #pragma unroll
            for (int i = 0; i < MR; ++i) {
                const uint4 a = load4u(f + ((k * KW + s) * MR + i) * 32);
                #pragma unroll
                for (int j = 0; j < S; ++j) {
                    const int pos = LEAD + s * DX + j;
                    accumulate_tile(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3], a,
                                    values[0][pos], values[1][pos]);
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < MR; ++i) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int oc = m * M + 16 * i + g + r * 8;
            float* out = y + ((size_t)n * CO + oc) * (OH * OW) + oy * OW;
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                #pragma unroll
                for (int j = 0; j < S; j += 4) {
                    const int col = ox + (2 * t + q) * S + j;
                    const int a = 2 * r + q;
                    // The 1024-column row contains only full tiles, so four adjacent stores fit.
                    *reinterpret_cast<float4*>(out + col) =
                        make_float4(acc[i][j][a], acc[i][j + 1][a],
                                    acc[i][j + 2][a], acc[i][j + 3][a]);
                }
            }
        }
    }
}

__global__ __launch_bounds__(64) void conv_transpose2d_kernel(const float* __restrict__ x,
                                                               const uint4* __restrict__ w,
                                                               float* __restrict__ y) {
    // Both the row stride and channel stride preserve 16-byte alignment.
    if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
        conv_transpose2d_tile<true>(x, w, y);
    } else {
        conv_transpose2d_tile<false>(x, w, y);
    }
}
// PART-END

// PART-START
torch::Tensor custom_conv_transpose(torch::Tensor input, torch::Tensor weight, int batch_size,
                                    int in_channels, int out_channels, int height, int width) {
    TORCH_CHECK(batch_size == input.size(0), "Batch size mismatch");
    auto output = torch::empty_like(input);
    if (batch_size == 0)
        return output;

    const float* x = input.data_ptr<float>();
    const float* w = weight.data_ptr<float>();
    float* y = output.data_ptr<float>();
    auto packed = torch::empty({WEIGHT_VECS, 4}, input.options().dtype(torch::kInt32));
    auto* packed_weight = reinterpret_cast<uint4*>(packed.data_ptr<int>());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    pack_filter_kernel<<<(WEIGHT_VECS + 127) / 128, 128, 0, stream>>>(w, packed_weight);
    dim3 grid(OH * TILES / 2, batch_size);
    conv_transpose2d_kernel<<<grid, 64, 0, stream>>>(x, packed_weight, y);
    return output;
}
// PART-END
