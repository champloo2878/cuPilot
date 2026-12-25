// PART-START
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>
// PART-END

// PART-START
namespace upper_triangular_gemm_kernels {
using namespace nvcuda;
constexpr int M = 4096, K = 4096, N = 4096, SPLIT_K = 1;
constexpr bool TRANSPOSE_B = 0, UPPER_TRIANGULAR = 1;
constexpr int BM = 64, BN = 128, K_STEP = 16, SHARED_PITCH = K_STEP + 8;
constexpr bool PIPELINE = 1;

struct alignas(8) Half4 {
    half2 xy, zw;
};

// Split each value into a rounded half and a half-precision residual.
__device__ __forceinline__ void split_float4(float4 f, half* high, half* low) {
    const half2 p = __floats2half2_rn(f.x, f.y), q = __floats2half2_rn(f.z, f.w);
    float2 a = __half22float2(p), b = __half22float2(q);
    *reinterpret_cast<Half4*>(high) = Half4{p, q};
    *reinterpret_cast<Half4*>(low) =
        Half4{__floats2half2_rn(f.x - a.x, f.y - a.y), __floats2half2_rn(f.z - b.x, f.w - b.y)};
}

constexpr int THREADS = BM * BN / 32;
constexpr int RA = BM * K_STEP / (THREADS * 4), RB = BN * K_STEP / (THREADS * 4);

template <bool Aligned>
__device__ __forceinline__ float4 load_float4(const float* p) {
    if constexpr (Aligned)
        return __ldg(reinterpret_cast<const float4*>(p));
    return make_float4(p[0], p[1], p[2], p[3]);
}

template <bool Aligned>
__device__ __forceinline__ void load_matmul_tile(const float* x, const float* w, int r0, int c0,
                                                 int t, int k, float4* ax, float4* bx) {
    #pragma unroll
    for (int j = 0; j < RA; j++) {
        int e = (j * THREADS + t) * 4;
        ax[j] = load_float4<Aligned>(x + (r0 + e / K_STEP) * K + k + e % K_STEP);
    }
    #pragma unroll
    for (int j = 0; j < RB; j++) {
        int e = (j * THREADS + t) * 4;
        int gi =
            TRANSPOSE_B ? (c0 + e / K_STEP) * K + k + e % K_STEP : (k + e / BN) * N + c0 + e % BN;
        bx[j] = load_float4<Aligned>(w + gi);
    }
}

// Check both lower triangles while clearing the lower half of the output.
template <bool Aligned>
__device__ __forceinline__ void check_lower_triangles_tile(const float* x, const float* w, float* y,
                                                           int* nontri) {
    constexpr int Width = 4, Groups = 1;
    const int start = blockIdx.x * blockDim.x * Width * Groups;
    const int row = start / N;
    // A block covers 1024 consecutive columns and never crosses a row boundary.
    if (start % N >= row)
        return;
    bool bad = false;
    #pragma unroll
    for (int j = 0; j < Groups; j++) {
        int i = start + (j * blockDim.x + threadIdx.x) * Width;
        int col = i % N;
        if (col < row) {
            float4 a = load_float4<Aligned>(x + i);
            float4 b = load_float4<Aligned>(w + i);
            // A vector straddling the diagonal may contain valid upper-triangular entries.
            bad |= (a.x != 0.f || b.x != 0.f) || (col + 1 < row && (a.y != 0.f || b.y != 0.f)) ||
                   (col + 2 < row && (a.z != 0.f || b.z != 0.f)) ||
                   (col + 3 < row && (a.w != 0.f || b.w != 0.f));
            *reinterpret_cast<float4*>(y + i) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    // Only one thread per failing block needs to set the flag.
    if (__syncthreads_or(bad) && threadIdx.x == 0)
        atomicExch(nontri, 1);
}

__global__ void check_lower_triangles_kernel(const float* x, const float* w, float* y,
                                             int* nontri) {
    if (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15u) == 0) {
        check_lower_triangles_tile<true>(x, w, y, nontri);
    } else {
        check_lower_triangles_tile<false>(x, w, y, nontri);
    }
}

// Restrict the K range only when both inputs are upper triangular.
template <bool Aligned>
__device__ __forceinline__ void
upper_tri_mul_tile(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                   const int* nontri, half (&a)[2][BM * SHARED_PITCH],
                   half (&b)[2][TRANSPOSE_B ? BN * SHARED_PITCH : K_STEP * (BN + 8)]) {
    constexpr int BP = TRANSPOSE_B ? SHARED_PITCH : BN + 8;
    const int r0 = blockIdx.y * BM, c0 = blockIdx.x * BN, t = threadIdx.x;
    if (UPPER_TRIANGULAR && r0 >= c0 + BN)
        return;
    const int wr = (t / 32 / (BN / 32)) * 32, wc = (t / 32 % (BN / 32)) * 32;
    using Af = wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major>;
    using Bf = wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major>;
    using Cf = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
    Cf acc[2][2], corr[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            wmma::fill_fragment(acc[i][j], 0.f);
            wmma::fill_fragment(corr[i][j], 0.f);
        }
    }
    // A nonzero entry below the diagonal requires the full K range.
    const bool tri = !*nontri;
    const int start = tri ? r0 : blockIdx.z * (K / SPLIT_K);
    const int finish = tri ? c0 + BN : start + K / SPLIT_K;
    float4 ax[RA], bx[RB];
    if constexpr (PIPELINE)
        load_matmul_tile<Aligned>(x, w, r0, c0, t, start, ax, bx);
    #pragma unroll 2
    for (int k = start; k < finish; k += K_STEP) {
        if constexpr (!PIPELINE)
            load_matmul_tile<Aligned>(x, w, r0, c0, t, k, ax, bx);
        #pragma unroll
        for (int j = 0; j < RA; j++) {
            int e = (j * THREADS + t) * 4;
            int ai = (e / K_STEP) * SHARED_PITCH + e % K_STEP;
            split_float4(ax[j], a[0] + ai, a[1] + ai);
        }
        #pragma unroll
        for (int j = 0; j < RB; j++) {
            int e = (j * THREADS + t) * 4;
            int bi = TRANSPOSE_B ? (e / K_STEP) * BP + e % K_STEP : (e / BN) * BP + e % BN;
            split_float4(bx[j], b[0] + bi, b[1] + bi);
        }
        __syncthreads();
        if (PIPELINE && k + K_STEP < finish)
            load_matmul_tile<Aligned>(x, w, r0, c0, t, k + K_STEP, ax, bx);
        #pragma unroll
        for (int q = 0; q < K_STEP; q += 16) {
            Af ah[2], al[2];
            Bf bh[2], bl[2];
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                int ai = (wr + 16 * i) * SHARED_PITCH + q,
                    bi = TRANSPOSE_B ? (wc + 16 * i) * BP + q : q * BP + wc + 16 * i;
                wmma::load_matrix_sync(ah[i], a[0] + ai, SHARED_PITCH);
                wmma::load_matrix_sync(al[i], a[1] + ai, SHARED_PITCH);
                wmma::load_matrix_sync(bh[i], b[0] + bi, BP);
                wmma::load_matrix_sync(bl[i], b[1] + bi, BP);
            }
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                #pragma unroll
                for (int j = 0; j < 2; j++) {
                    wmma::mma_sync(acc[i][j], ah[i], bh[j], acc[i][j]);
                    wmma::mma_sync(corr[i][j], al[i], bh[j], corr[i][j]);
                    wmma::mma_sync(corr[i][j], ah[i], bl[j], corr[i][j]);
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            #pragma unroll
            for (int q = 0; q < Cf::num_elements; q++)
                acc[i][j].x[q] += corr[i][j].x[q];
            int row = r0 + wr + i * 16, col = c0 + wc + j * 16;
            if (row <= col) {
                float* out = y + row * N + col;
                wmma::store_matrix_sync(out, acc[i][j], N, wmma::mem_row_major);
                // A diagonal WMMA tile also writes the lower half, so clear it after the store.
                if (row == col) {
                    __syncwarp();
                    #pragma unroll
                    for (int e = t % 32; e < 256; e += 32) {
                        if (e % 16 < e / 16)
                            out[(e / 16) * N + e % 16] = 0.f;
                    }
                }
            }
        }
    }
}

__global__ void upper_tri_mul_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                     float* __restrict__ y, const int* nontri) {
    constexpr int BP = TRANSPOSE_B ? SHARED_PITCH : BN + 8;
    __shared__ __align__(32) half a[2][BM * SHARED_PITCH];
    __shared__ __align__(32) half b[2][TRANSPOSE_B ? BN * SHARED_PITCH : K_STEP * BP];
    
    if (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15u) == 0) {
        upper_tri_mul_tile<true>(x, w, y, nontri, a, b);
    } else {
        upper_tri_mul_tile<false>(x, w, y, nontri, a, b);
    }
}
}
// PART-END

// PART-START
torch::Tensor upper_tri_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    const float* a_ptr = A.data_ptr<float>();
    const float* b_ptr = B.data_ptr<float>();
    using namespace upper_triangular_gemm_kernels;
    auto out = torch::empty({M, N}, A.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    
    dim3 grid(N / BN, M / BM);
    dim3 block(THREADS);
    auto nontri = torch::empty({1}, A.options().dtype(torch::kInt32));
    C10_CUDA_CHECK(cudaMemsetAsync(nontri.data_ptr<int>(), 0, sizeof(int), stream));
    check_lower_triangles_kernel<<<M * N / 1024, 256, 0, stream>>>(
        a_ptr, b_ptr, out.data_ptr<float>(), nontri.data_ptr<int>());
    upper_tri_mul_kernel<<<grid, block, 0, stream>>>(a_ptr, b_ptr, out.data_ptr<float>(),
                                                     nontri.data_ptr<int>());
    return out;
}
// PART-END