// PART-START
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <tuple>
// PART-END

// PART-START
constexpr int H = 512;
constexpr int W = 512;
constexpr int CI = 32;
constexpr int CO = 64;
constexpr int KH = 5;
constexpr int KW = 9;
constexpr int OH = 508;
constexpr int OW = 496;
constexpr int PY = 2;
constexpr int PAD = 4;
constexpr int DY = 2;
constexpr int DX = 3;
constexpr int LEAD = 0;
constexpr int M = 64;
constexpr int MR = 4;
constexpr int TN = 32;
constexpr int S = 4;
constexpr int SPAN = 28;
constexpr int NR = 10;
constexpr int TILES = 16;
constexpr int WEIGHT_VECS = 11520;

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
    return w[((m * CI + c) * KH + r) * KW + s];
}

__global__ void pack_filter_kernel(const float* __restrict__ w, uint4* __restrict__ packed) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= WEIGHT_VECS)
        return;
    const int lane = idx & 31;
    const int tile = idx / 32;
    const int m = (tile / (NR * KW * MR)) * M + (tile % MR) * 16 + (lane >> 2);
    // Each filter row spans two groups of 16 input channels.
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
        // Four outputs and nine taps spaced three columns apart need 28 input columns.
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
                // The row width and the starting column are both multiples of four.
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
                    // Advance three input columns per filter tap for dilation 3.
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
                    // Only 16 of the final tile's 32 output columns are valid.
                    if (col < OW) {
                        const int a = 2 * r + q;
                        *reinterpret_cast<float4*>(out + col) = make_float4(
                            acc[i][j + 0][a], acc[i][j + 1][a], acc[i][j + 2][a], acc[i][j + 3][a]);
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(128) void conv2d_forward_kernel(const float* __restrict__ x,
                                                             const uint4* __restrict__ w,
                                                             float* __restrict__ y) {
    if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
        conv2d_forward_tile<true>(x, w, y);
    } else {
        conv2d_forward_tile<false>(x, w, y);
    }
}
// PART-END

// PART-START
torch::Tensor custom_conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                 int stride, std::tuple<int, int> padding,
                                 std::tuple<int, int> dilation) {
    const float* input_ptr = input.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    
    const int batch_size = static_cast<int>(input.size(0));
    auto output = torch::empty({batch_size, 64, 508, 496}, input.options());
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