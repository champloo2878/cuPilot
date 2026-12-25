// PART-START
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
// PART-END

// PART-START
constexpr int H = 128;
constexpr int W = 256;
constexpr int CI = 64;
constexpr int CO = 128;
constexpr int KH = 3;
constexpr int KW = 5;
constexpr int OH = 130;
constexpr int OW = 260;
constexpr int PY = 2;
constexpr int PAD = 4;
constexpr int DY = 1;
constexpr int DX = 1;
constexpr int LEAD = 0;
constexpr int M = 64;
constexpr int MR = 4;
constexpr int TN = 32;
constexpr int S = 4;
constexpr int NR = 12;
constexpr int TILES = 9;
constexpr int WEIGHT_VECS = 15360;

__device__ __forceinline__ unsigned pack_half2(float a, float b) {
    unsigned p;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(p) : "f"(a), "f"(b));
    return p;
}

__device__ __forceinline__ uint4 load4u(const uint4* p) {
    return *p;
}

__device__ __forceinline__ float coeff(const float* w, int m, int c, int r, int s) {
    return w[((m * KH + r) * KW + s) * CI + c];
}

template <bool Aligned>
__device__ __forceinline__ float2 load_float2(const float* p) {
    if constexpr (Aligned)
        return *reinterpret_cast<const float2*>(p);
    return make_float2(p[0], p[1]);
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
    const int id = blockIdx.x * 4 + threadIdx.x / 32;
    if (id >= OH * TILES * (CO / M))
        return;
    const int n = blockIdx.y;
    const int m = id % (CO / M);
    const int tile_x = (id / (CO / M) % TILES) * TN;
    const int oy = id / ((CO / M) * TILES);
    const int ox = tile_x - (oy * OW & 2);
    const int g = (threadIdx.x & 31) / 4;
    const int t = threadIdx.x & 3;
    const uint4* f = w + m * NR * KW * MR * 32 + (threadIdx.x & 31);
    float acc[MR][S][4] = {};
    #pragma unroll 1
    for (int k = 0; k < NR; ++k) {
        const int ck = k % (CI / 16);
        const int ry = k / (CI / 16);
        
        const int iy = oy + ry * DY - PY;
        if ((unsigned)iy >= H)
            continue;
        const float* row = x + ((size_t)n * CI + 16 * ck + 2 * t) * (H * W) + iy * W;
        unsigned values[2][S / 2][KW + 1];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            unsigned self[S / 2 + 1][2];
            #pragma unroll
            for (int j = 0; j <= S / 2; ++j) {
                const int ix = ox + 16 * j + 2 * g - PAD + LEAD;
                float2 a = make_float2(0, 0), b = make_float2(0, 0);
                if ((unsigned)ix < W) {
                    const float* p = row + h * (8 * H * W) + ix;
                    a = load_float2<Aligned>(p);
                    b = load_float2<Aligned>(p + H * W);
                }
                self[j][0] = pack_half2(a.x, b.x);
                self[j][1] = pack_half2(a.y, b.y);
            }
            #pragma unroll
            for (int j = 0; j < S / 2; ++j) {
                values[h][j][0] = self[j][0];
                values[h][j][1] = self[j][1];
                #pragma unroll
                for (int z = 2; z < KW + 1; ++z) {
                    const int delta = z / 2;
                    const unsigned data = g < delta ? self[j + 1][z & 1] : self[j][z & 1];
                    const int source = ((g + delta) & 7) * 4 + t;
                    values[h][j][z] = __shfl_sync(0xffffffff, data, source);
                }
            }
        }
        
        #pragma unroll
        for (int s = 0; s < KW; ++s) {
            #pragma unroll
            for (int i = 0; i < MR; ++i) {
                const uint4 a = load4u(f + ((k * KW + s) * MR + i) * 32);
                #pragma unroll
                for (int j = 0; j < S; ++j) {
                    const int pos = s + (j & 1);
                    accumulate_tile(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3], a,
                                    values[0][j / 2][pos], values[1][j / 2][pos]);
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
            for (int j = 0; j < S / 2; ++j) {
                const int col = ox + j * 16 + 4 * t;
                const float a = acc[i][2 * j][2 * r];
                const float b = acc[i][2 * j + 1][2 * r];
                const float c = acc[i][2 * j][2 * r + 1];
                const float d = acc[i][2 * j + 1][2 * r + 1];
                if ((unsigned)col <= OW - 4) {
                    *reinterpret_cast<float4*>(out + col) = make_float4(a, b, c, d);
                } else if (col == -2) {
                    *reinterpret_cast<float2*>(out) = make_float2(c, d);
                } else if (col == OW - 2) {
                    *reinterpret_cast<float2*>(out + col) = make_float2(a, b);
                }
            }
        }
    }
}

__global__ __launch_bounds__(128) void conv_transpose2d_kernel(const float* __restrict__ x,
                                                               const uint4* __restrict__ w,
                                                               float* __restrict__ y) {
    if ((reinterpret_cast<uintptr_t>(x) & 7u) == 0) {
        conv_transpose2d_tile<true>(x, w, y);
    } else {
        conv_transpose2d_tile<false>(x, w, y);
    }
}
// PART-END

// PART-START
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight_reordered,
                                    int out_channels, int kernel_size0, int kernel_size1,
                                    int stride0, int stride1, int padding0, int padding1,
                                    int output_padding0, int output_padding1, int dilation0,
                                    int dilation1, int groups) {
    const float* input_ptr = input.data_ptr<float>();
    const float* weight_reordered_ptr = weight_reordered.data_ptr<float>();
    
    const int batch_size = static_cast<int>(input.size(0));
    auto output = torch::empty({batch_size, 128, 130, 260}, input.options());
    if (batch_size == 0)
        return output;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto packed = torch::empty({WEIGHT_VECS, 4}, input.options().dtype(torch::kInt32));
    auto* packed_weight = reinterpret_cast<uint4*>(packed.data_ptr<int>());
    pack_filter_kernel<<<(WEIGHT_VECS + 127) / 128, 128, 0, stream>>>(weight_reordered_ptr,
                                                                      packed_weight);

    dim3 block(128);
    dim3 grid((OH * TILES * (CO / M) + 3) / 4, batch_size);
    conv_transpose2d_kernel<<<grid, block, 0, stream>>>(input_ptr, packed_weight,
                                                        output.data_ptr<float>());
    return output;
}
// PART-END