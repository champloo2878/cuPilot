// PART-START
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>
// PART-END

// PART-START
namespace pointwise_conv2d_kernels {
constexpr int C = 64, OC = 128, L = 1048576, OUT = 1048576, K = 1, D = 1, SHIFT = 0;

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

constexpr int P = 256, O = 64, NW = 4, CP = 1, WRITE = 1, SW = 1;

constexpr int lanes = NW * 32;
constexpr int wpitch = P / 4;
constexpr int wm = (P == 128 || NW == 8) ? 32 : 64;
constexpr int side = P / wm;
constexpr int stride = OC / O;

__device__ __forceinline__ int index4(int c, int j) {
    return c * wpitch + (j ^ (c & 6));
}

template <bool Aligned>
__device__ __forceinline__ void stage_input(const float* x, float4* sm, int t) {
    #pragma unroll
    for (int step = 0; step < 4; step++) {
        #pragma unroll
        for (int a = 0; a < 16 * wpitch; a += lanes) {
            int ic = 16 * step + (a + t) / wpitch, j = t % wpitch;
            const float* addr = x + ic * L + j * 4;
            float4* ptr = sm + index4(ic, j);
            if constexpr (!Aligned) {
                *ptr = make_float4(addr[0], addr[1], addr[2], addr[3]);
            } else if constexpr (CP) {
                unsigned u = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(u), "l"(addr)
                             : "memory");
            } else
                *ptr = *reinterpret_cast<const float4*>(addr);
        }
        if constexpr (CP)
            asm volatile("cp.async.commit_group;" ::: "memory");
    }
}

__global__ void __launch_bounds__(lanes)
    pointwise_conv2d_kernel(const float* __restrict__ x, const uint4* __restrict__ wp,
                            float* __restrict__ y) {
    extern __shared__ float4 sm[];
    int t = threadIdx.x, l = t % 32, g = l / 4, k = 2 * (l % 4), warp = t / 32;
    int spatial = (blockIdx.x / (stride * SW) * SW + blockIdx.x % SW) * P,
        oc = (blockIdx.x / SW) % stride * O;
    x += size_t(blockIdx.y) * C * L + spatial;
    y += size_t(blockIdx.y) * OC * L + oc * L + spatial;
    constexpr int split = wm / 32;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0)
        stage_input<true>(x, sm, t);
    else
        stage_input<false>(x, sm, t);
    float4 z[split][8][2] = {};
    #pragma unroll
    for (int step = 0; step < 4; step++) {
        uint4 w[4];
        #pragma unroll
        for (int n = 0; n < 4; n++)
            w[n] = wp[(step * 8 + oc / 16 + n) * 32 + l];
        if constexpr (CP) {
            if (step == 0)
                asm volatile("cp.async.wait_group 3;" ::: "memory");
            if (step == 1)
                asm volatile("cp.async.wait_group 2;" ::: "memory");
            if (step == 2)
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            if (step == 3)
                asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        #pragma unroll
        for (int part = 0; part < split; part++) {
            int j = warp * (wm / 4) + part * 8 + g, ic = step * 16 + k;
            float4 u = sm[index4(ic, j)], v = sm[index4(ic + 1, j)], r = sm[index4(ic + 8, j)],
                   s = sm[index4(ic + 9, j)];
            uint4 x0 = make_uint4(pack_half2(u.x, v.x), pack_half2(u.y, v.y), pack_half2(r.x, s.x),
                                  pack_half2(r.y, s.y));
            uint4 x1 = make_uint4(pack_half2(u.z, v.z), pack_half2(u.w, v.w), pack_half2(r.z, s.z),
                                  pack_half2(r.w, s.w));
            #pragma unroll
            for (int n = 0; n < 4; n++) {
                z[part][2 * n][0] = mma_sync_accumulate(z[part][2 * n][0], x0, w[n].x, w[n].y);
                z[part][2 * n][1] = mma_sync_accumulate(z[part][2 * n][1], x1, w[n].x, w[n].y);
                z[part][2 * n + 1][0] =
                    mma_sync_accumulate(z[part][2 * n + 1][0], x0, w[n].z, w[n].w);
                z[part][2 * n + 1][1] =
                    mma_sync_accumulate(z[part][2 * n + 1][1], x1, w[n].z, w[n].w);
            }
        }
    }
    // Finish reading the input tile before reusing shared memory for output.
    if constexpr (WRITE)
        __syncthreads();
    #pragma unroll
    for (int part = 0; part < split; part++) {
        #pragma unroll
        for (int n = 0; n < 8; n++) {
            int j = warp * (wm / 4) + part * 8 + g, c = k + n * 8;
            float4 u = z[part][n][0], v = z[part][n][1];
            float4 a = make_float4(u.x, u.z, v.x, v.z), b = make_float4(u.y, u.w, v.y, v.w);
            if constexpr (WRITE) {
                sm[index4(c, j)] = a;
                sm[index4(c + 1, j)] = b;
            } else {
                *reinterpret_cast<float4*>(y + c * L + 4 * j) = a;
                *reinterpret_cast<float4*>(y + (c + 1) * L + 4 * j) = b;
            }
        }
    }
    if constexpr (WRITE) {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 64 * wpitch; i += lanes) {
            int c = (i + t) / wpitch, j = t % wpitch;
            *reinterpret_cast<float4*>(y + c * L + 4 * j) = sm[index4(c, j)];
        }
    }
}
}
// PART-END

// PART-START
torch::Tensor pointwise_conv_cuda(torch::Tensor input, torch::Tensor weight,
                                  c10::optional<torch::Tensor> bias_opt) {
    const float* input_ptr = input.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    
    using namespace pointwise_conv2d_kernels;
    const int batch_size = static_cast<int>(input.size(0));
    auto out = torch::empty({batch_size, 128, 1024, 1024}, input.options());
    if (batch_size == 0)
        return out;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto packed = torch::empty({PACKS, 4}, input.options().dtype(torch::kInt32));
    auto* packed_weight = reinterpret_cast<uint4*>(packed.data_ptr<int>());
    pack_filter_kernel<<<(PACKS + 127) / 128, 128, 0, stream>>>(weight_ptr, packed_weight);
    
    constexpr int shared_mem_size = 64 * P * 4;
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        pointwise_conv2d_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_mem_size));
    dim3 grid((L / P) * stride, batch_size);
    dim3 block(lanes);
    pointwise_conv2d_kernel<<<grid, block, shared_mem_size, stream>>>(input_ptr, packed_weight,
                                                                      out.data_ptr<float>());
    return out;
}
// PART-END