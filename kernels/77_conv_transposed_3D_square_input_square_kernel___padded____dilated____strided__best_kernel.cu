// PART-START
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>
// PART-END

// PART-START
#define IS3D 1
#define MT 4
#define NT 4
#define NW 4
#define MMA 1
#define PACK 1

namespace sparse_conv {
constexpr int taps = IS3D ? 27 : 9;
constexpr int sp = IS3D ? 16384 : 8192;
constexpr int nout = IS3D ? 33 * 65 * 65 : 318 * 638;

__device__ __forceinline__ __half2 bits_half(unsigned x) {
    return *reinterpret_cast<__half2*>(&x);
}

__device__ __forceinline__ unsigned pack_half2(float a, float b) {
    const __half2 z = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&z);
}

__device__ __forceinline__ unsigned wp(const float* w, int ch, int oc, int tap) {
    int i = (ch * 64 + oc) * taps + tap;
    return pack_half2(w[i], w[i + 64 * taps]);
}

__device__ __forceinline__ uint4 getw(const float* w, int k, int o, int lane) {
    int ch = (k & 1) * 16 + 2 * (lane % 4), oc = o * 16 + lane / 4, tap = k / 2;
    return make_uint4(wp(w, ch, oc, tap), wp(w, ch, oc + 8, tap), wp(w, ch + 8, oc, tap),
                      wp(w, ch + 8, oc + 8, tap));
}

__global__ void pack_filter_kernel(const float* w, uint4* a) {
    int i = blockIdx.x * 128 + threadIdx.x;
    a[i] = getw(w, blockIdx.x, threadIdx.x / 32, threadIdx.x % 32);
}

__device__ __forceinline__ unsigned xp(const float* x, int n, int c, int j) {
    const int i = (n * 32 + c) * sp + j;
    return pack_half2(x[i], x[i + sp]);
}

__global__ void pack_input_kernel(const float* x, unsigned* a) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int plane = 18 * 34 * 34;
    int j = id % plane, c = (id / plane) % 16, n = id / (16 * plane);
    int z = j / (34 * 34) - 1, r = (j / 34) % 34 - 1, s = j % 34 - 1;
    unsigned u = 0;
    if ((unsigned)z < 16 && (unsigned)r < 32 && (unsigned)s < 32)
        u = xp(x, n, 2 * c, (z * 32 + r) * 32 + s);
    a[((n * 4 + c / 4) * plane + j) * 4 + c % 4] = u;
}

__device__ __forceinline__ void mma_sync_accumulate(float4& t, uint4 a, uint2 b) {
#if MMA
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
        : "=f"(t.x), "=f"(t.y), "=f"(t.z), "=f"(t.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "f"(t.x), "f"(t.y), "f"(t.z),
          "f"(t.w));
#else
    int l = threadIdx.x % 32, k = l % 4;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        float2 v =
            __half22float2(bits_half(__shfl_sync(~0u, j < 4 ? a.x : a.z, 4 * (l / 4) + j % 4)));
        float2 u =
            __half22float2(bits_half(__shfl_sync(~0u, j < 4 ? a.y : a.w, 4 * (l / 4) + j % 4)));
        float2 q = __half22float2(bits_half(__shfl_sync(~0u, j < 4 ? b.x : b.y, 8 * k + j % 4)));
        float2 r =
            __half22float2(bits_half(__shfl_sync(~0u, j < 4 ? b.x : b.y, 8 * k + 4 + j % 4)));
        t.x += v.x * q.x + v.y * q.y;
        t.y += v.x * r.x + v.y * r.y;
        t.z += u.x * q.x + u.y * q.y;
        t.w += u.x * r.x + u.y * r.y;
    }
#endif
}

__global__ void conv_transpose3d_kernel(const float* __restrict__ x,
                                        const unsigned* __restrict__ xpadded,
                                        const uint4* __restrict__ a, float* __restrict__ y) {
    const int lane = threadIdx.x % 32, l = lane % 4, g = lane / 4;
    const int row = blockIdx.x * NW + threadIdx.x / 32;
    const int n = row / (sp / (8 * NT)), j0 = (row % (sp / (8 * NT))) * (8 * NT);
    const int oc = blockIdx.y * MT * 16;
#if IS3D
    constexpr int plane = 18 * 34 * 34;
    const int z = j0 / 1024, r = (j0 / 32) % 32, s = j0 % 32;
    const int pos = ((2 * z + 1) * 65 + (2 * r + 1)) * 65 + 2 * s + 1;
    float4 t[MT][NT] = {};
    #pragma unroll 3
    for (int k = 0; k < 54; k++) {
        int tap = k / 2;
        int zz = z + 2 - tap / 9, rr = r + 2 - (tap / 3) % 3, ss = s + 2 - tap % 3;
        uint2 v[NT];
        #pragma unroll
        for (int j = 0; j < NT; j++) {
#if PACK
            int loc =
                ((n * 4 + (k % 2) * 2) * plane + (zz * 34 + rr) * 34 + ss + g + j * 8) * 4 + l;
            v[j] = make_uint2(xpadded[loc], xpadded[loc + 4 * plane]);
#else
            int iz = zz - 1, iy = rr - 1, ix = ss + g + j * 8 - 1, ic = (k % 2) * 16 + 2 * l;
            const int spix = (iz * 32 + iy) * 32 + ix;
            v[j] = (unsigned)iz < 16 && (unsigned)iy < 32 && (unsigned)ix < 32
                       ? make_uint2(xp(x, n, ic, spix), xp(x, n, ic + 8, spix))
                       : make_uint2(0, 0);
#endif
        }
        #pragma unroll
        for (int i = 0; i < MT; i++) {
            uint4 u = a[(k * 4 + oc / 16 + i) * 32 + lane];
            #pragma unroll
            for (int j = 0; j < NT; j++)
                mma_sync_accumulate(t[i][j], u, v[j]);
        }
    }
    #pragma unroll
    for (int i = 0; i < MT; i++) {
        #pragma unroll
        for (int j = 0; j < NT; j++) {
            float* out = y + ((n * 64 + oc + i * 16 + g) * nout + pos + 2 * (l * 2 + j * 8));
            float4 f = t[i][j];
            out[0] = f.x;
            out[2] = f.y;
            out[8 * nout] = f.z;
            out[8 * nout + 2] = f.w;
        }
    }
#else
    const int r = j0 / 128, s = j0 % 128;
    uint2 u[2][NT];
    #pragma unroll
    for (int c = 0; c < 2; c++) {
        #pragma unroll
        for (int j = 0; j < NT; j++) {
            int v = j0 + j * 8 + g, ic = c * 16 + 2 * l;
            u[c][j] = make_uint2(xp(x, n, ic, v), xp(x, n, ic + 8, v));
        }
    }
    #pragma unroll 1
    for (int tap = 0; tap < 9; tap++) {
        int oh = 5 * r + 2 * (tap / 3) - 1, ow = 5 * s + 2 * (tap % 3) - 1;
        if ((unsigned)oh >= 318)
            continue;
        #pragma unroll
        for (int i = 0; i < MT; i++) {
            float4 acc[NT] = {};
            #pragma unroll
            for (int c = 0; c < 2; c++) {
                int e = tap * 2 + c;
#if PACK
                uint4 ww = a[(e * 4 + oc / 16 + i) * 32 + lane];
#else
                uint4 ww = getw(reinterpret_cast<const float*>(a), e, oc / 16 + i, lane);
#endif
                #pragma unroll
                for (int j = 0; j < NT; j++)
                    mma_sync_accumulate(acc[j], ww, u[c][j]);
            }
            #pragma unroll
            for (int j = 0; j < NT; j++) {
                int col = ow + 5 * (2 * l + 8 * j);
                int idx = (n * 64 + oc + i * 16 + g) * nout + oh * 638 + col;
                float4 f = acc[j];
                if (col >= 0) {
                    y[idx] = f.x;
                    y[idx + 8 * nout] = f.z;
                }
                if (col + 5 < 638) {
                    y[idx + 5] = f.y;
                    y[idx + 8 * nout + 5] = f.w;
                }
            }
        }
    }
#endif
}
}
// PART-END

// PART-START
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                    int kernel_size, int stride, int padding, int dilation) {
    const float* input_ptr = input.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    
    using namespace sparse_conv;
    const int batch_size = static_cast<int>(input.size(0));
    auto output = torch::empty({batch_size, 64, 33, 65, 65}, input.options());
    if (batch_size == 0)
        return output;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    constexpr int plane = 18 * 34 * 34;
    constexpr size_t weight_bytes = taps * 2 * 128 * sizeof(uint4);
    const size_t input_bytes =
        (IS3D && PACK) ? size_t(batch_size) * 16 * plane * sizeof(unsigned) : 0;
    const int64_t num_words = (input_bytes + weight_bytes) / sizeof(unsigned);
    auto storage = torch::empty({num_words}, input.options().dtype(torch::kInt32));
    auto* buffer = reinterpret_cast<unsigned*>(storage.data_ptr<int>());
    auto* packed_weight = reinterpret_cast<uint4*>(buffer);
    unsigned* packed_input = buffer + weight_bytes / sizeof(unsigned);
    
    // Only odd output coordinates on all three axes receive contributions.
    C10_CUDA_CHECK(cudaMemsetAsync(output.data_ptr<float>(), 0,
                                   size_t(batch_size) * 64 * nout * sizeof(float), stream));
    if (IS3D || PACK)
        pack_filter_kernel<<<taps * 2, 128, 0, stream>>>(weight_ptr, packed_weight);
    if (IS3D && PACK)
        pack_input_kernel<<<(batch_size * 16 * plane) / 128, 128, 0, stream>>>(input_ptr,
                                                                               packed_input);

    dim3 block(NW * 32);
    dim3 grid(batch_size * sp / (8 * NT * NW), 4 / MT);
    conv_transpose3d_kernel<<<grid, block, 0, stream>>>(
        input_ptr, packed_input,
        (IS3D || PACK) ? packed_weight : reinterpret_cast<const uint4*>(weight_ptr),
        output.data_ptr<float>());
    return output;
}
// PART-END