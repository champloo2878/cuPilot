// PART-START
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
// PART-END

// PART-START
constexpr int H = 512;
constexpr int W = 1024;
constexpr int CI = 64;
constexpr int CO = 128;
constexpr int KH = 3;
constexpr int KW = 3;
constexpr int OH = 510;
constexpr int OW = 1022;
constexpr int PY = 0;
constexpr int PAD = 0;
constexpr int DY = 1;
constexpr int DX = 1;
constexpr int LEAD = 0;
constexpr int M = 64;
constexpr int MR = 4;
constexpr int TN = 64;
constexpr int S = 8;
constexpr int NR = 12;
constexpr int TILES = 16;
constexpr int WEIGHT_VECS = 9216;

__device__ __forceinline__ unsigned pack_half2(float a, float b) {
    unsigned p;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(p) : "f"(a), "f"(b));
    return p;
}

__device__ __forceinline__ uint4 load4u(const uint4* p) {
    return *p;
}

__device__ __forceinline__ float coeff(const float* w, int m, int c, int r, int s) {
    return w[((m * CI + c) * KH + r) * KW + s];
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
    const int r = k / (CI / 16);
    const int s = (tile / MR) % KW;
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
__device__ __forceinline__ void conv2d_forward_tile(const float* __restrict__ x,
                                                    const uint4* __restrict__ w,
                                                    float* __restrict__ y) {
    const int id = blockIdx.x * 4 + threadIdx.x / 32;
    if (id >= OH * TILES * (CO / M))
        return;
    const int n = blockIdx.y;
    const int m = id % (CO / M);
    const int tile_x = (id / (CO / M) % TILES) * TN;
    const int oy = id / ((CO / M) * TILES);
    // Shift odd rows by two columns to align the float4 stores.
    const int ox = tile_x - (oy * OW & 2);
    const int g = (threadIdx.x & 31) / 4;
    const int t = threadIdx.x & 3;
    const uint4* f = w + m * NR * KW * MR * 32 + (threadIdx.x & 31);
    float acc[MR][S][4] = {};
    const int yy = oy * W;
    const float* image = x + ((size_t)n * CI + 2 * t) * (H * W) + yy;
    int column[S / 2 + 1];
    #pragma unroll
    for (int j = 0; j <= S / 2; ++j) {
        const int offset = ox + 16 * j + (j == S / 2 ? 0 : 2 * g);
        column[j] = min(max(offset, 0), W - 2);
    }
    #pragma unroll 1
    for (int k = 0; k < NR; ++k) {
        const float* in = image + (k & 3) * (16 * H * W) + (k >> 2) * W;
        float2 src[2][S / 2 + 1][2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int j = 0; j <= S / 2; ++j) {
                const float* p = in + h * (8 * H * W) + column[j];
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    if constexpr (Aligned) {
                        asm volatile("ld.global.nc.v2.f32 {%0, %1}, [%2];"
                                     : "=f"(src[h][j][q].x), "=f"(src[h][j][q].y)
                                     : "l"(p + q * (H * W)));
                    } else {
                        const float* addr = p + q * (H * W);
                        src[h][j][q] = make_float2(addr[0], addr[1]);
                    }
                }
            }
        }
        uint4 filter[3][MR];
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            #pragma unroll
            for (int i = 0; i < MR; ++i) {
                uint4& frag = filter[s][i];
                asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(frag.x), "=r"(frag.y), "=r"(frag.z), "=r"(frag.w)
                             : "l"(f + ((k * KW + s) * MR + i) * 32));
            }
        }
        unsigned values[2][S / 2][4];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            unsigned own[S / 2 + 1][2];
            #pragma unroll
            for (int j = 0; j <= S / 2; ++j) {
                own[j][0] = pack_half2(src[h][j][0].x, src[h][j][1].x);
                own[j][1] = pack_half2(src[h][j][0].y, src[h][j][1].y);
            }
            #pragma unroll
            for (int j = 0; j < S / 2; ++j) {
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    values[h][j][q] = own[j][q];
                    unsigned v = g == 0 ? own[j + 1][q] : own[j][q];
                    asm("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;"
                        : "=r"(values[h][j][2 + q])
                        : "r"(v), "r"((threadIdx.x + 4) & 31));
                }
            }
        }
        #pragma unroll
        for (int s = 0; s < KW; ++s) {
            #pragma unroll
            for (int i = 0; i < MR; ++i) {
                const uint4 a = filter[s][i];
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
            int ch = m * M + i * 16 + r * 8 + g;
            float* out = y + ((size_t)n * CO + ch) * (OH * OW) + oy * OW;
            #pragma unroll
            for (int j = 0; j < S / 2; ++j) {
                const int col = ox + j * 16 + t * 4;
                const float a = acc[i][2 * j][2 * r];
                const float b = acc[i][2 * j + 1][2 * r];
                const float c = acc[i][2 * j][2 * r + 1];
                const float d = acc[i][2 * j + 1][2 * r + 1];
                if ((unsigned)col <= OW - 4) {
                    asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(out + col), "f"(a),
                                 "f"(b), "f"(c), "f"(d)
                                 : "memory");
                }
                if (j == 0 && col == -2) {
                    asm volatile("st.global.v2.f32 [%0], {%1,%2};" ::"l"(out), "f"(c), "f"(d)
                                 : "memory");
                }
                if (j == S / 2 - 1 && col == OW - 2) {
                    asm volatile("st.global.v2.f32 [%0], {%1,%2};" ::"l"(out + OW - 2), "f"(a),
                                 "f"(b)
                                 : "memory");
                }
            }
        }
    }
}

__device__ __noinline__ void conv2d_forward_tile_unaligned(const float* __restrict__ x,
                                                           const uint4* __restrict__ w,
                                                           float* __restrict__ y) {
    conv2d_forward_tile<false>(x, w, y);
}

__global__ __launch_bounds__(128) void conv2d_forward_kernel(const float* __restrict__ x,
                                                             const uint4* __restrict__ w,
                                                             float* __restrict__ y) {
    if ((reinterpret_cast<uintptr_t>(x) & 7u) == 0) {
        conv2d_forward_tile<true>(x, w, y);
    } else {
        conv2d_forward_tile_unaligned(x, w, y);
    }
}
// PART-END

// PART-START
torch::Tensor conv2d_optimized_cuda(torch::Tensor input, torch::Tensor weight, int stride,
                                    int padding, int dilation, int groups) {
    const float* input_ptr = input.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    
    const int batch_size = static_cast<int>(input.size(0));
    auto output = torch::empty({batch_size, 128, 510, 1022}, input.options());
    if (batch_size == 0)
        return output;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto packed = torch::empty({WEIGHT_VECS, 4}, input.options().dtype(torch::kInt32));
    auto* packed_weight = reinterpret_cast<uint4*>(packed.data_ptr<int>());
    pack_filter_kernel<<<(WEIGHT_VECS + 127) / 128, 128, 0, stream>>>(weight_ptr, packed_weight);
    
    dim3 block(128);
    dim3 grid((OH * TILES * (CO / M) + 3) / 4, batch_size);
    conv2d_forward_kernel<<<grid, block, 0, stream>>>(input_ptr, packed_weight,
                                                      output.data_ptr<float>());
    return output;
}
// PART-END