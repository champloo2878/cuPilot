// PART-START
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>
#include <type_traits>
// PART-END

// PART-START
namespace sdpa {
using namespace nvcuda;
constexpr int M = 512, D = 1024;

__device__ __forceinline__ float4 load_float4(const float* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0)
        return *reinterpret_cast<const float4*>(p);
    return make_float4(p[0], p[1], p[2], p[3]);
}

__global__ void convert_to_half_kernel(const float* __restrict__ in, half2* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 a = load_float4(in + 4 * i);
    out[2 * i] = __floats2half2_rn(a.x, a.y);
    out[2 * i + 1] = __floats2half2_rn(a.z, a.w);
}

// Use transposed keys for the scores and row-major values for the output.
template <bool QK, int BM, int BN, int BK>
__global__ void attention_matmul_kernel(const half* __restrict__ a, const half* __restrict__ b,
                                        float* __restrict__ dst) {
    using namespace wmma;
    constexpr int N = QK ? M : D, K = QK ? D : M, AS = BK + 8, BS = (QK ? BK : BN) + 8;
    constexpr int R = 2, C = 4, NW = (BM / (R * 16)) * (BN / (C * 16));
    __shared__ __align__(32) half sma[2][BM * AS], smb[2][(QK ? BN : BK) * BS];
    int head = blockIdx.z, r = blockIdx.y * BM, c = blockIdx.x * BN;
    int t = threadIdx.x, wi = t / 32, wr = wi / (BN / (C * 16)) * (R * 16),
        wc = wi % (BN / (C * 16)) * (C * 16);
    a += (head * M + r) * K;
    b += head * N * K + (QK ? c * K : c);
    fragment<accumulator, 16, 16, 16, float> acc[R][C];
    #pragma unroll
    for (int i = 0; i < R * C; i++)
        fill_fragment(acc[i / C][i % C], 0.f);
    auto issue = [&](int k, int stage) {
        #pragma unroll
        for (int i = t * 8; i < BM * BK; i += NW * 32 * 8) {
            unsigned dst_addr = __cvta_generic_to_shared(sma[stage] + i / BK * AS + i % BK);
            const half* src = a + i / BK * K + k + i % BK;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst_addr), "l"(src)
                         : "memory");
        }
        #pragma unroll
        for (int i = t * 8; i < BN * BK; i += NW * 32 * 8) {
            constexpr int L = QK ? BK : BN;
            unsigned dst_addr = __cvta_generic_to_shared(smb[stage] + i / L * BS + i % L);
            const half* src = b + (QK ? i / L * K + k : (k + i / L) * N) + i % L;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst_addr), "l"(src)
                         : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    issue(0, 0);
    for (int k = 0; k < K; k += BK) {
        int stage = (k / BK) & 1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (k + BK < K)
            issue(k + BK, stage ^ 1);
        const half *sa = sma[stage], *sb = smb[stage];
        #pragma unroll
        for (int u = 0; u < BK; u += 16) {
            fragment<matrix_a, 16, 16, 16, half, row_major> x[R];
            fragment<matrix_b, 16, 16, 16, half,
                     typename std::conditional<QK, col_major, row_major>::type>
                y[C];
            #pragma unroll
            for (int j = 0; j < R; j++) {
                load_matrix_sync(x[j], sa + (wr + j * 16) * AS + u, AS);
            }
            #pragma unroll
            for (int j = 0; j < C; j++) {
                load_matrix_sync(y[j], sb + (QK ? (wc + j * 16) * BS + u : u * BS + wc + j * 16),
                                 BS);
            }
            #pragma unroll
            for (int i = 0; i < R * C; i++)
                mma_sync(acc[i / C][i % C], x[i / C], y[i % C], acc[i / C][i % C]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < R * C; i++)
        store_matrix_sync(dst + (head * M + r + wr + i / C * 16) * N + c + wc + i % C * 16,
                          acc[i / C][i % C], N, mem_row_major);
}

// Subtract the row maximum and scale by 1 / sqrt(1024) before exponentiation.
__global__ void scaled_softmax_kernel(const float4* __restrict__ logits, half2* __restrict__ prob) {
    int t = threadIdx.x, idx = blockIdx.x * 128 + t;
    float4 a = logits[idx];
    float m = fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w));
    __shared__ float maxbuf[4], sumbuf[4];
    for (int step = 16; step; step >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, step));
    if (t % 32 == 0)
        maxbuf[t / 32] = m;
    __syncthreads();
    m = fmaxf(fmaxf(maxbuf[0], maxbuf[1]), fmaxf(maxbuf[2], maxbuf[3]));
    a.x = expf((a.x - m) / 32.f);
    a.y = expf((a.y - m) / 32.f);
    a.z = expf((a.z - m) / 32.f);
    a.w = expf((a.w - m) / 32.f);
    float s = (a.x + a.y) + (a.z + a.w);
    for (int step = 16; step; step >>= 1)
        s += __shfl_xor_sync(0xffffffff, s, step);
    if (t % 32 == 0)
        sumbuf[t / 32] = s;
    __syncthreads();
    float z = 1.f / ((sumbuf[0] + sumbuf[1]) + (sumbuf[2] + sumbuf[3]));
    prob[idx * 2] = __floats2half2_rn(a.x * z, a.y * z);
    prob[idx * 2 + 1] = __floats2half2_rn(a.z * z, a.w * z);
}
}
// PART-END

// PART-START
torch::Tensor fused_attention_cuda(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    TORCH_CHECK(Q.sizes() == K.sizes() && Q.sizes() == V.sizes() &&
                    Q.scalar_type() == K.scalar_type() && Q.scalar_type() == V.scalar_type() &&
                    (Q.scalar_type() == at::kFloat || Q.scalar_type() == at::kHalf),
                "Q, K and V must have matching shapes and types.");

    using namespace sdpa;
    auto output = torch::empty(Q.sizes(), Q.options().dtype(torch::kFloat32));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int num_heads = static_cast<int>(Q.size(0)) * 32;
    const int64_t size = int64_t(num_heads) * M * D;
    {
        auto q = Q.to(at::kFloat);
        auto k = K.to(at::kFloat);
        auto v = V.to(at::kFloat);
        auto buffer = torch::empty({3, size}, Q.options().dtype(torch::kHalf));
        auto* a = reinterpret_cast<half*>(buffer.data_ptr<at::Half>());
        half* b = a + size;
        half* c = b + size;
        
        convert_to_half_kernel<<<size / 1024, 256, 0, stream>>>(q.data_ptr<float>(),
                                                                reinterpret_cast<half2*>(a));
        convert_to_half_kernel<<<size / 1024, 256, 0, stream>>>(k.data_ptr<float>(),
                                                                reinterpret_cast<half2*>(b));

        constexpr int TM = 128, TN = 128, TK = 32;
        constexpr int block_size = TM * TN / (2 * 4 * 8);
        dim3 score_grid(M / TN, M / TM, num_heads);
        attention_matmul_kernel<true, TM, TN, TK><<<score_grid, block_size, 0, stream>>>(
            a, b, reinterpret_cast<float*>(c));
        scaled_softmax_kernel<<<num_heads * M, 128, 0, stream>>>(reinterpret_cast<const float4*>(c),
                                                                 reinterpret_cast<half2*>(a));

        convert_to_half_kernel<<<size / 1024, 256, 0, stream>>>(v.data_ptr<float>(),
                                                                reinterpret_cast<half2*>(b));
        dim3 output_grid(D / TN, M / TM, num_heads);
        attention_matmul_kernel<false, TM, TN, TK><<<output_grid, block_size, 0, stream>>>(
            a, b, output.data_ptr<float>());
    }
    return output.to(Q.scalar_type());
}
// PART-END