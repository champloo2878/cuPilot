#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

__device__ __forceinline__ void convert8_f2h(const float* __restrict__ src, __half* __restrict__ dst) {
    const float4 v0 = *reinterpret_cast<const float4*>(src);
    const float4 v1 = *reinterpret_cast<const float4*>(src + 4);
    __half2 h0 = __floats2half2_rn(v0.x, v0.y);
    __half2 h1 = __floats2half2_rn(v0.z, v0.w);
    __half2 h2 = __floats2half2_rn(v1.x, v1.y);
    __half2 h3 = __floats2half2_rn(v1.z, v1.w);
    uint4 o;
    o.x = *reinterpret_cast<const unsigned int*>(&h0);
    o.y = *reinterpret_cast<const unsigned int*>(&h1);
    o.z = *reinterpret_cast<const unsigned int*>(&h2);
    o.w = *reinterpret_cast<const unsigned int*>(&h3);
    *reinterpret_cast<uint4*>(dst) = o;
}

__global__ void convert_f2h_generic_kernel(const float* __restrict__ A, const float* __restrict__ B, __half* __restrict__ dst, long nA, long nB) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = nA + nB;
    if (i < total) {
        if (i < nA) dst[i] = __float2half(A[i]);
        else dst[i] = __float2half(B[i - nA]);
    }
}

__global__ void convert_f2h_fixed_kernel(const float* __restrict__ A, const float* __restrict__ B, __half* __restrict__ dst) {
    const int bid = blockIdx.x;
    constexpr int A_BLOCKS = 8192;
    constexpr long N_A = 2048L * 8192L;
    if (bid < A_BLOCKS) {
        long chunk = (long)bid * 256L + threadIdx.x;
        long i = chunk << 3;
        convert8_f2h(A + i, dst + i);
    } else {
        long chunk = (long)(bid - A_BLOCKS) * 256L + threadIdx.x;
        long i = chunk << 3;
        convert8_f2h(B + i, dst + N_A + i);
    }
}

__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16_full(unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void mma_f16(float* d, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void st_global_cs_float2(float* addr, float2 v) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1,%2};" :: "l"(addr), "f"(v.x), "f"(v.y) : "memory");
}

__device__ __forceinline__ void red_add_f32(float* addr, float val) {
    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(addr), "f"(val) : "memory");
}

namespace mmopt_sk {

constexpr int BM = 256;
constexpr int BN = 128;
constexpr int BK = 64;
constexpr int NT = 512;
constexpr int A_H = BM * BK;
constexpr int B_H = BK * BN;
constexpr int STAGE_H = A_H + B_H;
constexpr int NSTAGE = 3;
constexpr int SMEM_BYTES = NSTAGE * STAGE_H * (int)sizeof(__half);

__device__ __forceinline__ void load_stage(__half* sbase,
                                           const __half* __restrict__ A,
                                           const __half* __restrict__ B,
                                           int m0, int n0, int k0, int tid) {
    constexpr int K = 8192;
    constexpr int N = 4096;
    __half* As = sbase;
    __half* Bs = sbase + A_H;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = j * NT + tid;
        const int r = idx >> 3;
        const int c = idx & 7;
        const int p = c ^ (r & 7);
        cp_async16_full(smem_addr(As + r * BK + p * 8),
                        A + (size_t)(m0 + r) * K + (k0 + c * 8));
    }

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int idx = j * NT + tid;
        const int r = idx >> 4;
        const int c = idx & 15;
        const int p = c ^ (r & 7);
        cp_async16_full(smem_addr(Bs + r * BN + p * 8),
                        B + (size_t)(k0 + r) * N + (n0 + c * 8));
    }
}

__global__ void __launch_bounds__(NT, 1)
gemm_streamk_kernel(const __half* __restrict__ A,
                    const __half* __restrict__ B,
                    float* __restrict__ C,
                    int num_ctas) {
    constexpr int M = 2048;
    constexpr int K = 8192;
    constexpr int N = 4096;
    constexpr int nk = K / BK;
    constexpr int MTILES = M / BM;
    constexpr int NTILES = N / BN;
    constexpr int total_tiles = MTILES * NTILES;
    constexpr int total_work = total_tiles * nk;

    extern __shared__ __align__(16) __half smem[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;

    const int row_off = (lane & 7) + 8 * ((lane >> 3) & 1);

    const int cta_id = blockIdx.x;
    // total_work == 32768 and grid <= total_work, so cta_id * total_work fits in 32 bits.
    const int start = (cta_id * total_work) / num_ctas;
    const int end = ((cta_id + 1) * total_work) / num_ctas;

    if (start >= end) return;

    int tile_s = start / nk;
    int k_s = start % nk;
    int tile_e = (end - 1) / nk;
    int k_e = (end - 1) % nk;

    for (int tile = tile_s; tile <= tile_e; ++tile) {
        int k_start = (tile == tile_s) ? k_s : 0;
        int k_end = (tile == tile_e) ? k_e : nk - 1;
        int nk_iter = k_end - k_start + 1;

        int bm_idx = tile % MTILES;
        int bn_idx = tile / MTILES;
        int m0 = bm_idx * BM;
        int n0 = bn_idx * BN;

        float acc[4][4][4];
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.0f;

        int read_stage = 0;
        int write_stage = NSTAGE - 1;

        #pragma unroll
        for (int s = 0; s < NSTAGE - 1; ++s) {
            int k_load = k_start + s;
            if (k_load <= k_end) {
                load_stage(smem + s * STAGE_H, A, B, m0, n0, k_load * BK, tid);
            }
            cp_commit();
        }

        #pragma unroll 2
        for (int i = 0; i < nk_iter; ++i) {
            cp_wait<NSTAGE - 2>();
            __syncthreads();

            const __half* As = smem + read_stage * STAGE_H;
            const __half* Bs = As + A_H;

            #pragma unroll
            for (int ks = 0; ks < BK / 16; ++ks) {
                uint32_t a[4][4];
                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int row = wm * 64 + mt * 16 + row_off;
                    const int cchunk = ks * 2 + (lane >> 4);
                    const int p = cchunk ^ (row & 7);
                    ldmatrix_x4(a[mt], smem_addr(As + row * BK + p * 8));
                }

                uint32_t b[4][2];
                #pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    const int row = ks * 16 + row_off;
                    const int cchunk = wn * 4 + jj * 2 + (lane >> 4);
                    const int p = cchunk ^ (row & 7);
                    uint32_t r[4];
                    ldmatrix_x4_trans(r, smem_addr(Bs + row * BN + p * 8));
                    b[2*jj][0] = r[0];
                    b[2*jj][1] = r[1];
                    b[2*jj+1][0] = r[2];
                    b[2*jj+1][1] = r[3];
                }

                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        mma_f16(acc[mt][nt], a[mt], b[nt]);
                    }
                }
            }

            int k_load = k_start + i + NSTAGE - 1;
            if (k_load <= k_end) {
                load_stage(smem + write_stage * STAGE_H, A, B, m0, n0, k_load * BK, tid);
            }
            cp_commit();

            if (++read_stage == NSTAGE) read_stage = 0;
            if (++write_stage == NSTAGE) write_stage = 0;
        }

        cp_wait<0>();
        __syncthreads();

        bool full = (k_start == 0 && k_end == nk - 1);
        const int g = lane >> 2;
        const int t = lane & 3;
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int row_base = m0 + wm * 64 + mt * 16 + g;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = n0 + wn * 32 + nt * 8 + 2 * t;
                const size_t off = (size_t)row_base * N + col;
                const size_t off2 = (size_t)(row_base + 8) * N + col;
                if (full) {
                    st_global_cs_float2(C + off, make_float2(acc[mt][nt][0], acc[mt][nt][1]));
                    st_global_cs_float2(C + off2, make_float2(acc[mt][nt][2], acc[mt][nt][3]));
                } else {
                    red_add_f32(C + off, acc[mt][nt][0]);
                    red_add_f32(C + off + 1, acc[mt][nt][1]);
                    red_add_f32(C + off2, acc[mt][nt][2]);
                    red_add_f32(C + off2 + 1, acc[mt][nt][3]);
                }
            }
        }
    }
}

}  // namespace mmopt_sk

__global__ void naive_gemm_kernel(const __half* __restrict__ A,
                                  const __half* __restrict__ B,
                                  float* __restrict__ C,
                                  int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += __half2float(A[(size_t)row * K + k]) * __half2float(B[(size_t)k * N + col]);
        }
        C[(size_t)row * N + col] = sum;
    }
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    auto Ac = A.contiguous();
    auto Bc = B.contiguous();
    const int M = (int)Ac.size(0);
    const int K = (int)Ac.size(1);
    const int N = (int)Bc.size(1);

    auto C = torch::empty({M, N}, Ac.options());
    if (M == 0 || N == 0) return C;
    if (K == 0) { C.zero_(); return C; }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto opt_h = Ac.options().dtype(torch::kFloat16);
    const long nA = (long)M * (long)K;
    const long nB = (long)K * (long)N;
    auto combined = torch::empty({nA + nB}, opt_h);
    __half* Ah = reinterpret_cast<__half*>(combined.data_ptr());
    __half* Bh = Ah + nA;

    const bool fixed = (M == 2048 && K == 8192 && N == 4096);
    if (fixed) {
        convert_f2h_fixed_kernel<<<24576, 256, 0, stream>>>(Ac.data_ptr<float>(), Bc.data_ptr<float>(), Ah);
    } else {
        const long total = nA + nB;
        const long blocks = (total + 255) / 256;
        convert_f2h_generic_kernel<<<(unsigned)blocks, 256, 0, stream>>>(Ac.data_ptr<float>(), Bc.data_ptr<float>(), Ah, nA, nB);
    }

    if (fixed) {
        cudaMemsetAsync(C.data_ptr<float>(), 0, (size_t)M * N * sizeof(float), stream);

        int device = 0;
        cudaGetDevice(&device);
        static int configured_device = -1;
        static int sm_count = 0;
        static int active_blocks = 0;
        if (configured_device != device) {
            cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
            cudaError_t aerr = cudaFuncSetAttribute((const void*)mmopt_sk::gemm_streamk_kernel,
                                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                    mmopt_sk::SMEM_BYTES);
            TORCH_CHECK(aerr == cudaSuccess,
                        "cudaFuncSetAttribute(MaxDynamicSharedMemorySize=", mmopt_sk::SMEM_BYTES,
                        ") failed: ", cudaGetErrorString(aerr));
            cudaError_t oerr = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &active_blocks, (const void*)mmopt_sk::gemm_streamk_kernel, mmopt_sk::NT, mmopt_sk::SMEM_BYTES);
            if (oerr != cudaSuccess) active_blocks = 0;
            configured_device = device;
        }

        int grid = sm_count * (active_blocks > 0 ? active_blocks : 1);
        constexpr int total_work = (2048 / mmopt_sk::BM) * (4096 / mmopt_sk::BN) * (8192 / mmopt_sk::BK);
        if (grid > total_work) grid = total_work;
        mmopt_sk::gemm_streamk_kernel<<<grid, mmopt_sk::NT, mmopt_sk::SMEM_BYTES, stream>>>(
            Ah, Bh, C.data_ptr<float>(), grid);
        cudaError_t lerr = cudaGetLastError();
        TORCH_CHECK(lerr == cudaSuccess, "gemm_streamk_kernel launch failed: ", cudaGetErrorString(lerr));
    } else {
        dim3 block(16, 16);
        dim3 grid((N + 15) / 16, (M + 15) / 16);
        naive_gemm_kernel<<<grid, block, 0, stream>>>(Ah, Bh, C.data_ptr<float>(), M, K, N);
    }

    return C;
}