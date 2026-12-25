// PART-START
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAException.h>
// PART-END

// PART-START
namespace sparse_conv {
constexpr int taps = 9, sp = 8192, nout = 318 * 638;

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

__device__ __forceinline__ void mma_sync_accumulate(float4& t, uint4 a, uint2 b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
        : "=f"(t.x), "=f"(t.y), "=f"(t.z), "=f"(t.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "f"(t.x), "f"(t.y), "f"(t.z),
          "f"(t.w));
}

constexpr int nw = 8, fuse = 1;

__global__ void __launch_bounds__(nw * 32)
    conv_transpose2d_kernel(const float* __restrict__ x, const uint4* __restrict__ a,
                            float* __restrict__ y) {
    __shared__ float s[16][648];
    int n = blockIdx.z, oc = blockIdx.y * 16, h = blockIdx.x;
    // Only remainders 0, 2 and 4 select a filter row.
    int rem = (h + 1) % 5;
    // A contributing input row satisfies h + 1 = 5 * iy + 2 * kh.
    int kh = rem / 2, iy = (h + 1) / 5;
    int lane = threadIdx.x % 32, g = lane / 4, l = lane % 4, wid = threadIdx.x / 32;
    constexpr int groups = 16 / nw;
    if ((rem & 1) == 0) {
        uint4 filt[3][2];
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            #pragma unroll
            for (int c = 0; c < 2; c++)
                filt[k][c] = a[(((3 * kh + k) * 2 + c) * 4 + blockIdx.y) * 32 + lane];
        }
        #pragma unroll
        for (int j = 0; j < groups; j++) {
            int col = (wid * groups + j) * 8;
            uint2 u[2];
            #pragma unroll
            for (int c = 0; c < 2; c++) {
                int z = iy * 128 + col + g, ic = 16 * c + 2 * l;
                u[c] = make_uint2(xp(x, n, ic, z), xp(x, n, ic + 8, z));
            }
            int pos = (col + 2 * l) * 5;
            #pragma unroll
            for (int k = 0; k < 3; k++) {
                float4 t = make_float4(0, 0, 0, 0);
                mma_sync_accumulate(t, filt[k][0], u[0]);
                mma_sync_accumulate(t, filt[k][1], u[1]);
                // Cropping places output column zero at shared index two.
                int q = pos + 2 * k + 1;
                s[g][q] = t.x;
                s[g][q + 5] = t.y;
                s[g + 8][q] = t.z;
                s[g + 8][q + 5] = t.w;
                // The three taps occupy alternating columns, leaving two gaps per stride.
                if (k < 2) {
                    s[g][q + 1] = 0;
                    s[g][q + 6] = 0;
                    s[g + 8][q + 1] = 0;
                    s[g + 8][q + 6] = 0;
                }
            }
        }
        __syncthreads();
    } else if (!fuse)
        return;
    #pragma unroll
    for (int i = wid; i < 16; i += nw) {
        float2* out = reinterpret_cast<float2*>(y + ((n * 64 + oc + i) * 318 + h) * 638);
        #pragma unroll
        for (int j = 0; j < 320; j += 32) {
            int col = j + lane;
            // The 638 output columns form 319 pairs. Unmatched rows contain zeros.
            if (col < 319)
                out[col] =
                    (rem & 1) ? make_float2(0, 0) : *reinterpret_cast<float2*>(&s[i][2 + 2 * col]);
        }
    }
}
}
// PART-END

// PART-START
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, int stride,
                                    int padding, int dilation) {
    const float* input_ptr = input.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    
    using namespace sparse_conv;
    const int batch_size = static_cast<int>(input.size(0));
    auto output = torch::empty({batch_size, 64, 318, 638}, input.options());
    if (batch_size == 0)
        return output;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto packed = torch::empty({18 * 128, 4}, input.options().dtype(torch::kInt32));
    auto* packed_weight = reinterpret_cast<uint4*>(packed.data_ptr<int>());
    if (!fuse)
        C10_CUDA_CHECK(cudaMemsetAsync(output.data_ptr<float>(), 0,
                                       size_t(batch_size) * 64 * nout * sizeof(float), stream));
    pack_filter_kernel<<<18, 128, 0, stream>>>(weight_ptr, packed_weight);
    
    dim3 grid(318, 4, batch_size);
    dim3 block(nw * 32);
    conv_transpose2d_kernel<<<grid, block, 0, stream>>>(input_ptr, packed_weight,
                                                        output.data_ptr<float>());
    return output;
}
// PART-END